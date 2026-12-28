//! PyO3 + NumPy bindings for `briscola-core`.
//!
//! Every batched call allocates its output NumPy arrays once, copies the
//! actions into a small Rust buffer, releases the GIL and then runs the whole
//! batch in Rust. No Python loop over environments happens anywhere.

use std::slice;

use briscola_core::cards::{trick_follower_wins, NUM_CARDS};
use briscola_core::env::{
    EnvState, RewardMode, StepError, StepErrorReason, NO_SEAT, RESULT_UNDECIDED,
};
use briscola_core::render::render_env;
use briscola_core::sample::{sample_games as core_sample_games, Policy};
use briscola_core::vec::{
    VecBriscola as CoreVec, StepBuffers, OBS_DIM, OBS_VERSION,
};
use numpy::ndarray::Dimension;
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

// ---------------------------------------------------------------------------
// Raw output buffers
// ---------------------------------------------------------------------------

/// A raw pointer that we promise is safe to send into `Python::detach`.
/// The pointed-to memory is a freshly allocated NumPy array owned by a
/// `Bound` kept alive on the caller's stack frame; Python cannot see the
/// array until the call returns.
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}

struct RawOut {
    obs: Option<SendPtr<f32>>,
    mask: Option<SendPtr<u8>>,
    next_seat: SendPtr<u8>,
    done: SendPtr<u8>,
    rewards: SendPtr<f32>,
    points: SendPtr<u16>,
    trick_winner: SendPtr<u8>,
}

impl RawOut {
    /// SAFETY: every pointer must come from `allocate_outputs(n, ..)` and the
    /// corresponding arrays must stay alive and un-aliased for `'a`.
    #[inline]
    unsafe fn buffers<'a>(&'a mut self, n: usize) -> StepBuffers<'a> {
        StepBuffers {
            obs: self
                .obs
                .map(|p| slice::from_raw_parts_mut(p.0, n * OBS_DIM)),
            mask: self
                .mask
                .map(|p| slice::from_raw_parts_mut(p.0, n * NUM_CARDS)),
            next_seat: slice::from_raw_parts_mut(self.next_seat.0, n),
            done: slice::from_raw_parts_mut(self.done.0, n),
            rewards: slice::from_raw_parts_mut(self.rewards.0, 2 * n),
            points: slice::from_raw_parts_mut(self.points.0, 2 * n),
            trick_winner: slice::from_raw_parts_mut(self.trick_winner.0, n),
        }
    }
}

struct OutArrays<'py> {
    obs: Option<Bound<'py, PyArray2<f32>>>,
    mask: Option<Bound<'py, PyArray2<bool>>>,
    next_seat: Bound<'py, PyArray1<u8>>,
    done: Bound<'py, PyArray1<bool>>,
    rewards: Bound<'py, PyArray2<f32>>,
    points: Bound<'py, PyArray2<u16>>,
    trick_winner: Bound<'py, PyArray1<u8>>,
}

fn mut_ptr<'py, T: Element, D: Dimension>(
    arr: &Bound<'py, PyArray<T, D>>,
) -> PyResult<SendPtr<T>> {
    let mut guard = arr.readwrite();
    let slice = guard.as_slice_mut().map_err(|_| {
        PyRuntimeError::new_err("freshly allocated output array is unexpectedly non-contiguous")
    })?;
    Ok(SendPtr(slice.as_mut_ptr()))
}

fn allocate_outputs<'py>(
    py: Python<'py>,
    n: usize,
    with_obs: bool,
) -> PyResult<(OutArrays<'py>, RawOut)> {
    let obs = if with_obs {
        Some(PyArray2::<f32>::zeros(py, [n, OBS_DIM], false))
    } else {
        None
    };
    let mask = if with_obs {
        Some(PyArray2::<bool>::zeros(py, [n, NUM_CARDS], false))
    } else {
        None
    };
    let next_seat = PyArray1::<u8>::zeros(py, n, false);
    let done = PyArray1::<bool>::zeros(py, n, false);
    let rewards = PyArray2::<f32>::zeros(py, [n, 2], false);
    let points = PyArray2::<u16>::zeros(py, [n, 2], false);
    let trick_winner = PyArray1::<u8>::zeros(py, n, false);

    let raw = RawOut {
        obs: match &obs {
            Some(a) => Some(mut_ptr(a)?),
            None => None,
        },
        mask: match &mask {
            Some(a) => Some(SendPtr(mut_ptr(a)?.0 as *mut u8)),
            None => None,
        },
        next_seat: mut_ptr(&next_seat)?,
        done: SendPtr(mut_ptr(&done)?.0 as *mut u8),
        rewards: mut_ptr(&rewards)?,
        points: mut_ptr(&points)?,
        trick_winner: mut_ptr(&trick_winner)?,
    };
    Ok((
        OutArrays {
            obs,
            mask,
            next_seat,
            done,
            rewards,
            points,
            trick_winner,
        },
        raw,
    ))
}

// ---------------------------------------------------------------------------
// Input extraction and error conversion
// ---------------------------------------------------------------------------

fn extract_actions(actions: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<i64>> {
    let py = actions.py();
    let len_err = || PyValueError::new_err(format!("actions must have shape ({n},)"));
    // Fast paths: 1-D contiguous int64 / int32 NumPy arrays (zero copy).
    if let Ok(a) = actions.cast::<PyArray1<i64>>() {
        let ro = a.readonly();
        if let Ok(s) = ro.as_slice() {
            if s.len() != n {
                return Err(len_err());
            }
            return Ok(s.to_vec());
        }
    }
    if let Ok(a) = actions.cast::<PyArray1<i32>>() {
        let ro = a.readonly();
        if let Ok(s) = ro.as_slice() {
            if s.len() != n {
                return Err(len_err());
            }
            return Ok(s.iter().map(|&v| v as i64).collect());
        }
    }
    // General fallback: any array-like of integers (lists, other integer
    // dtypes, non-contiguous views). The Python wrapper validates dtype/shape
    // before calling; this keeps the extension usable directly as well.
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "int64")?;
    // ascontiguousarray also copies non-contiguous int64 views so that the
    // slice below is always available.
    let arr = np.call_method("ascontiguousarray", (actions,), Some(&kwargs))?;
    let arr = arr.cast::<PyArray1<i64>>().map_err(|_| len_err())?;
    if arr.ndim() != 1 || arr.shape()[0] != n {
        return Err(len_err());
    }
    let ro = arr.readonly();
    let s = ro.as_slice().map_err(|_| len_err())?;
    Ok(s.to_vec())
}

fn extract_seeds(seeds: Option<&Bound<'_, PyAny>>, n: usize) -> PyResult<Option<Vec<u64>>> {
    let Some(obj) = seeds else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(n);
    for item in obj.try_iter()? {
        let item = item?;
        let v: u64 = item
            .extract()
            .map_err(|_| PyValueError::new_err("seeds must be integers in [0, 2**64)"))?;
        out.push(v);
    }
    if out.len() != n {
        return Err(PyValueError::new_err(format!(
            "seeds must have length {} (got {})",
            n,
            out.len()
        )));
    }
    Ok(Some(out))
}

fn step_error_to_py(e: StepError, n: usize) -> PyErr {
    let msg = match e.reason {
        StepErrorReason::CardOutOfRange => format!(
            "env {}: invalid action {}: card ids must be in 0..39",
            e.env, e.action
        ),
        StepErrorReason::CardNotInHand => format!(
            "env {}: invalid action {}: card is not in the acting seat's hand",
            e.env, e.action
        ),
        StepErrorReason::GameOver => format!(
            "env {}: game is over and auto_reset=False; call reset() before stepping again",
            e.env
        ),
        StepErrorReason::BadBatchSize => {
            format!("actions must have shape ({n},), got {} actions", e.action)
        }
    };
    PyValueError::new_err(msg)
}

fn parse_reward(reward: &str) -> PyResult<RewardMode> {
    match reward {
        "win" => Ok(RewardMode::Win),
        "margin" => Ok(RewardMode::Margin),
        other => Err(PyValueError::new_err(format!(
            "unknown reward {other:?}: expected 'win' or 'margin'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Batched engine
// ---------------------------------------------------------------------------

#[pyclass(module = "briscola_vec._briscolavec", name = "VecBriscola")]
struct VecBriscola {
    inner: CoreVec,
}

#[pymethods]
impl VecBriscola {
    #[new]
    #[pyo3(signature = (num_envs, seed = 0, reward = "win", auto_reset = true))]
    fn new(num_envs: usize, seed: u64, reward: &str, auto_reset: bool) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let mode = parse_reward(reward)?;
        Ok(Self {
            inner: CoreVec::new(num_envs, seed, mode, auto_reset),
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.base_seed
    }

    #[getter]
    fn auto_reset(&self) -> bool {
        self.inner.auto_reset
    }

    #[getter]
    fn reward(&self) -> &'static str {
        match self.inner.reward {
            RewardMode::Win => "win",
            RewardMode::Margin => "margin",
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "VecBriscola(num_envs={}, seed={}, reward='{}', auto_reset={})",
            self.inner.num_envs(),
            self.inner.base_seed,
            self.reward(),
            self.inner.auto_reset
        )
    }

    /// Re-deal every slot at game counter 0. `seeds=None` uses the
    /// constructor seed for every slot; otherwise `seeds[i]` is slot i's base
    /// seed for this and all later auto-reset games.
    #[pyo3(signature = (seeds = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.inner.num_envs();
        let seeds = extract_seeds(seeds, n)?;
        let (outs, mut raw) = allocate_outputs(py, n, true)?;
        let inner = &mut self.inner;
        // Length was validated by `extract_seeds`, so `reset` cannot fail.
        py.detach(move || {
            let _ = inner.reset(seeds.as_deref());
            let buffers = unsafe { raw.buffers(n) };
            inner.encode_reset(buffers);
        });
        Ok((
            outs.obs.expect("obs allocated"),
            outs.mask.expect("mask allocated"),
            outs.next_seat,
            outs.done,
            outs.rewards,
            outs.points,
            outs.trick_winner,
        ))
    }

    /// Advance every slot by one decision. See docs/api.md for the exact
    /// semantics of done / auto-reset / terminal observations.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.inner.num_envs();
        let acts = extract_actions(actions, n)?;
        let (outs, mut raw) = allocate_outputs(py, n, true)?;
        let inner = &mut self.inner;
        let res = py.detach(move || {
            let buffers = unsafe { raw.buffers(n) };
            inner.step(&acts, buffers)
        });
        res.map_err(|e| step_error_to_py(e, n))?;
        Ok((
            outs.obs.expect("obs allocated"),
            outs.mask.expect("mask allocated"),
            outs.next_seat,
            outs.done,
            outs.rewards,
            outs.points,
            outs.trick_winner,
        ))
    }

    /// Engine-only step: same state update and info arrays as `step`, but no
    /// observation or mask encoding. Returns
    /// `(next_seat, done, rewards, points, trick_winner)`.
    fn step_engine<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.inner.num_envs();
        let acts = extract_actions(actions, n)?;
        let (outs, mut raw) = allocate_outputs(py, n, false)?;
        let inner = &mut self.inner;
        let res = py.detach(move || {
            let buffers = unsafe { raw.buffers(n) };
            inner.step(&acts, buffers)
        });
        res.map_err(|e| step_error_to_py(e, n))?;
        Ok((
            outs.next_seat,
            outs.done,
            outs.rewards,
            outs.points,
            outs.trick_winner,
        ))
    }

    /// Observation, legal mask and seat to act for the *current* state of
    /// every slot, without stepping anything. Returns `(obs, mask, next_seat)`.
    fn observe<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.inner.num_envs();
        let (outs, mut raw) = allocate_outputs(py, n, true)?;
        let buffers = unsafe { raw.buffers(n) };
        self.inner.encode_observe(buffers);
        Ok((
            outs.obs.expect("obs allocated"),
            outs.mask.expect("mask allocated"),
            outs.next_seat,
        ))
    }

    /// Greedy action (card id) for every slot; 255 when no seat is to act.
    fn greedy_actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let n = self.inner.num_envs();
        let arr = PyArray1::<u8>::zeros(py, n, false);
        {
            let mut guard = arr.readwrite();
            let s = guard.as_slice_mut().map_err(|_| {
                PyRuntimeError::new_err("freshly allocated output array is not contiguous")
            })?;
            for (i, slot) in s.iter_mut().enumerate() {
                *slot = self.inner.envs[i].greedy_action();
            }
        }
        Ok(arr)
    }

    /// Privileged training/debug view from the perspective of the seat to act
    /// next. Returned dict:
    ///   opp_hand:    bool[n, 40]   opponent hand one-hot (zeros if no seat acts)
    ///   stock_order: uint8[n, 34]  stock draw order, index 0 drawn first,
    ///                              zero-padded past stock_len
    ///   stock_len:   uint8[n]
    ///   next_seat:   uint8[n]
    fn privileged<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.num_envs();
        let opp_hand = PyArray2::<bool>::zeros(py, [n, NUM_CARDS], false);
        let stock_order = PyArray2::<u8>::zeros(py, [n, 34], false);
        let stock_len = PyArray1::<u8>::zeros(py, n, false);
        let next_seat_arr = PyArray1::<u8>::zeros(py, n, false);
        {
            let mut g_opp = opp_hand.readwrite();
            let s_opp = g_opp.as_slice_mut().map_err(|_| {
                PyRuntimeError::new_err("freshly allocated output array is not contiguous")
            })?;
            let mut g_stock = stock_order.readwrite();
            let s_stock = g_stock.as_slice_mut().map_err(|_| {
                PyRuntimeError::new_err("freshly allocated output array is not contiguous")
            })?;
            let mut g_len = stock_len.readwrite();
            let s_len = g_len.as_slice_mut().map_err(|_| {
                PyRuntimeError::new_err("freshly allocated output array is not contiguous")
            })?;
            let mut g_seat = next_seat_arr.readwrite();
            let s_seat = g_seat.as_slice_mut().map_err(|_| {
                PyRuntimeError::new_err("freshly allocated output array is not contiguous")
            })?;
            for i in 0..n {
                let env = &self.inner.envs[i];
                s_seat[i] = env.next_seat;
                s_len[i] = env.stock_len;
                for k in 0..env.stock_len as usize {
                    s_stock[i * 34 + k] = env.stock[env.stock_len as usize - 1 - k];
                }
                if env.next_seat < 2 {
                    let mut m = env.hands[1 - env.next_seat as usize];
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        s_opp[i * NUM_CARDS + c] = true;
                        m &= m - 1;
                    }
                }
            }
        }
        let d = PyDict::new(py);
        d.set_item("opp_hand", opp_hand)?;
        d.set_item("stock_order", stock_order)?;
        d.set_item("stock_len", stock_len)?;
        d.set_item("next_seat", next_seat_arr)?;
        Ok(d)
    }

    /// Complete internal state of every slot as a dict of NumPy arrays
    /// (debugging / analysis / replay import). Keys: hands (bool[n,2,40]),
    /// stock_order (uint8[n,34], draw order), stock_len, briscola_card,
    /// briscola_suit, table_card (40 = none), leader, next_seat (2 = no seat),
    /// points (uint16[n,2]), tricks_done, last_trick_winner (2 = none yet),
    /// done (bool[n]), result (uint8[n], 0/1/2, 255 while unfinished),
    /// seen_mask, stock_mask, game_counter, rng_state.
    fn full_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.num_envs();
        let mut hands: Vec<Vec<Vec<bool>>> = Vec::with_capacity(n);
        let mut stock_order: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut stock_len = Vec::with_capacity(n);
        let mut briscola_card = Vec::with_capacity(n);
        let mut briscola_suit = Vec::with_capacity(n);
        let mut table_card = Vec::with_capacity(n);
        let mut leader = Vec::with_capacity(n);
        let mut next_seat = Vec::with_capacity(n);
        let mut points: Vec<Vec<u16>> = Vec::with_capacity(n);
        let mut tricks_done = Vec::with_capacity(n);
        let mut last_trick_winner = Vec::with_capacity(n);
        let mut done = Vec::with_capacity(n);
        let mut result = Vec::with_capacity(n);
        let mut seen_mask = Vec::with_capacity(n);
        let mut stock_mask = Vec::with_capacity(n);
        let mut game_counter = Vec::with_capacity(n);
        let mut rng_state = Vec::with_capacity(n);

        for env in &self.inner.envs {
            let mut h = vec![vec![false; NUM_CARDS]; 2];
            for seat in 0..2 {
                let mut m = env.hands[seat];
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    h[seat][c] = true;
                    m &= m - 1;
                }
            }
            hands.push(h);
            let mut so = vec![0u8; 34];
            for k in 0..env.stock_len as usize {
                so[k] = env.stock[env.stock_len as usize - 1 - k];
            }
            stock_order.push(so);
            stock_len.push(env.stock_len);
            briscola_card.push(env.briscola_card);
            briscola_suit.push(env.briscola_suit);
            table_card.push(env.table_card);
            leader.push(env.leader);
            next_seat.push(env.next_seat);
            points.push(vec![env.points[0], env.points[1]]);
            tricks_done.push(env.tricks_done);
            last_trick_winner.push(env.last_trick_winner);
            done.push(env.done);
            result.push(env.result);
            seen_mask.push(env.seen);
            stock_mask.push(env.stock_mask);
            game_counter.push(env.game_counter);
            rng_state.push(env.rng.state());
        }

        let d = PyDict::new(py);
        d.set_item(
            "hands",
            PyArray3::from_vec3(py, &hands)
                .map_err(|_| PyRuntimeError::new_err("failed to build hands array"))?,
        )?;
        d.set_item(
            "stock_order",
            PyArray2::from_vec2(py, &stock_order)
                .map_err(|_| PyRuntimeError::new_err("failed to build stock_order array"))?,
        )?;
        d.set_item("stock_len", PyArray1::from_vec(py, stock_len))?;
        d.set_item("briscola_card", PyArray1::from_vec(py, briscola_card))?;
        d.set_item("briscola_suit", PyArray1::from_vec(py, briscola_suit))?;
        d.set_item("table_card", PyArray1::from_vec(py, table_card))?;
        d.set_item("leader", PyArray1::from_vec(py, leader))?;
        d.set_item("next_seat", PyArray1::from_vec(py, next_seat))?;
        d.set_item(
            "points",
            PyArray2::from_vec2(py, &points)
                .map_err(|_| PyRuntimeError::new_err("failed to build points array"))?,
        )?;
        d.set_item("tricks_done", PyArray1::from_vec(py, tricks_done))?;
        d.set_item(
            "last_trick_winner",
            PyArray1::from_vec(py, last_trick_winner),
        )?;
        d.set_item("done", PyArray1::from_vec(py, done))?;
        d.set_item("result", PyArray1::from_vec(py, result))?;
        d.set_item("seen_mask", PyArray1::from_vec(py, seen_mask))?;
        d.set_item("stock_mask", PyArray1::from_vec(py, stock_mask))?;
        d.set_item("game_counter", PyArray1::from_vec(py, game_counter))?;
        d.set_item("rng_state", PyArray1::from_vec(py, rng_state))?;
        Ok(d)
    }

    /// Overwrite one slot with an explicit position. This is a low-level
    /// helper for tests, custom positions, and replay import (the Python
    /// `Game` facade uses it for `Game.from_dict`). The slot's RNG stream and
    /// base seed are left unchanged.
    ///
    /// `stock` is in stack layout: `stock[0]` is the briscola at the bottom
    /// (drawn last), `stock[-1]` is drawn next. `table_card=40` means empty.
    /// `seen=None` defaults to just the exposed briscola.
    #[pyo3(signature = (env_index, hand0, hand1, stock, briscola_card, table_card, leader, points0, points1, tricks_done, seen = None, last_trick_winner = 2, game_counter = 0))]
    #[allow(clippy::too_many_arguments)]
    fn set_state<'py>(
        &mut self,
        env_index: usize,
        hand0: u64,
        hand1: u64,
        stock: Vec<i64>,
        briscola_card: u8,
        table_card: u8,
        leader: u8,
        points0: u16,
        points1: u16,
        tricks_done: u8,
        seen: Option<u64>,
        last_trick_winner: u8,
        game_counter: u64,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        if env_index >= n {
            return Err(PyIndexError::new_err(format!(
                "env_index {env_index} out of range for {} environments",
                n
            )));
        }
        if stock.len() > 34 {
            return Err(PyValueError::new_err("stock has more than 34 cards"));
        }
        let mut stock_bytes = Vec::with_capacity(stock.len());
        for &c in &stock {
            if !(0..NUM_CARDS as i64).contains(&c) {
                return Err(PyValueError::new_err(format!(
                    "stock card {c} is out of range 0..39"
                )));
            }
            stock_bytes.push(c as u8);
        }
        if briscola_card as usize >= NUM_CARDS {
            return Err(PyValueError::new_err(format!(
                "briscola_card {briscola_card} is out of range 0..39"
            )));
        }
        if table_card as usize > NUM_CARDS {
            return Err(PyValueError::new_err(format!(
                "table_card {table_card} must be in 0..40 (40 = empty)"
            )));
        }
        if leader > 1 {
            return Err(PyValueError::new_err("leader must be 0 or 1"));
        }
        if tricks_done > 20 {
            return Err(PyValueError::new_err("tricks_done must be in 0..20"));
        }
        if last_trick_winner > 2 {
            return Err(PyValueError::new_err(
                "last_trick_winner must be 0, 1 or 2 (none)",
            ));
        }
        if hand0 >> 40 != 0 || hand1 >> 40 != 0 {
            return Err(PyValueError::new_err(
                "hand bitmasks may only use bits 0..39",
            ));
        }
        if let Some(s) = seen {
            if s >> 40 != 0 {
                return Err(PyValueError::new_err("seen may only use bits 0..39"));
            }
        }
        let mut st = EnvState::from_parts(
            hand0,
            hand1,
            &stock_bytes,
            briscola_card,
            table_card,
            leader,
            [points0, points1],
            tricks_done,
        );
        st.seen = seen.unwrap_or(1u64 << briscola_card);
        st.last_trick_winner = last_trick_winner;
        st.game_counter = game_counter;
        self.inner.envs[env_index] = st;
        Ok(())
    }

    /// Pretty-print one slot's complete state (debugging aid).
    #[pyo3(signature = (env_index = 0))]
    fn render(&self, env_index: usize) -> PyResult<String> {
        let n = self.inner.num_envs();
        if env_index >= n {
            return Err(PyIndexError::new_err(format!(
                "env_index {env_index} out of range for {} environments",
                n
            )));
        }
        Ok(render_env(&self.inner.envs[env_index]))
    }
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Play `n` complete games in Rust with a built-in policy ("random" or
/// "greedy"). Returns `(points uint16[n,2], results uint8[n])` where results
/// are 0 (seat 0 won), 1 (seat 1 won) or 2 (60-60 tie).
#[pyfunction]
#[pyo3(signature = (n, seed = 0, policy = "random"))]
fn sample_games<'py>(
    py: Python<'py>,
    n: usize,
    seed: u64,
    policy: &str,
) -> PyResult<(Bound<'py, PyArray2<u16>>, Bound<'py, PyArray1<u8>>)> {
    let pol = Policy::from_name(policy).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown policy {policy:?}: expected 'random' or 'greedy'"
        ))
    })?;
    let points = PyArray2::<u16>::zeros(py, [n, 2], false);
    let results = PyArray1::<u8>::zeros(py, n, false);
    let p_ptr = mut_ptr(&points)?;
    let r_ptr = mut_ptr(&results)?;
    py.detach(move || {
        let p_ptr = p_ptr;
        let r_ptr = r_ptr;
        let p = unsafe { slice::from_raw_parts_mut(p_ptr.0, 2 * n) };
        let r = unsafe { slice::from_raw_parts_mut(r_ptr.0, n) };
        core_sample_games(n, seed, pol, p, r);
    });
    Ok((points, results))
}

/// Seat that wins a trick (`led` is the leader's card, `follow` the
/// follower's card). Pure function over the engine's lookup table.
#[pyfunction]
fn trick_winner(led: u8, follow: u8, briscola_suit: u8, leader: u8) -> PyResult<u8> {
    if led as usize >= NUM_CARDS || follow as usize >= NUM_CARDS {
        return Err(PyValueError::new_err("card ids must be in 0..39"));
    }
    if briscola_suit > 3 {
        return Err(PyValueError::new_err("briscola_suit must be in 0..3"));
    }
    if leader > 1 {
        return Err(PyValueError::new_err("leader must be 0 or 1"));
    }
    if trick_follower_wins(briscola_suit, led, follow) {
        Ok(1 - leader)
    } else {
        Ok(leader)
    }
}

#[pymodule]
fn _briscolavec(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecBriscola>()?;
    m.add_function(wrap_pyfunction!(self::sample_games, m)?)?;
    m.add_function(wrap_pyfunction!(trick_winner, m)?)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("OBS_VERSION", OBS_VERSION)?;
    m.add("NO_SEAT", NO_SEAT)?;
    m.add("RESULT_UNDECIDED", RESULT_UNDECIDED)?;
    Ok(())
}
