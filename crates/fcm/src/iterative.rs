//! Conjugate gradients with a preconditioner, stopped by an estimate of the error in the energy
//! norm: how a system is solved whose factor is too large ([`crate::solve`]).
//!
//! For K x = b with K symmetric and positive definite, an approximate inverse M⁻¹ of the same
//! kind ([`crate::schwarz`]) and x₀ = 0, a step is
//!
//! γ_j = (r_j, z_j) / (p_j, K p_j),  x_{j+1} = x_j + γ_j p_j,  r_{j+1} = r_j − γ_j K p_j,
//! z_{j+1} = M⁻¹ r_{j+1},  p_{j+1} = z_{j+1} + (r_{j+1}, z_{j+1}) / (r_j, z_j) p_j,
//!
//! from r₀ = b and p₀ = z₀ = M⁻¹ b.
//!
//! # When it stops, and what that says
//! In exact arithmetic each step takes γ_j (r_j, z_j) off the square of the error's energy
//! norm, ‖x − x_j‖² = (x − x_j)ᵀ K (x − x_j), so that over any d steps
//!
//! ‖x − x_j‖² = ν + ‖x − x_{j+d}‖²,  ν = Σ_{i=j}^{j+d−1} γ_i (r_i, z_i)
//!
//! (Z. Strakoš, P. Tichý, *Error estimation in preconditioned conjugate gradients*, BIT Numer.
//! Math. 45:789–817, 2005; without a preconditioner it is equation (4.4) of their *On error
//! estimation in the conjugate gradient method and why it works in finite precision
//! computations*, Electron. Trans. Numer. Anal. 13:56–80, 2002, which attributes it to
//! Theorem 6:1 of Hestenes and Stiefel, 1952). With x₀ = 0 the sum over all the steps taken is
//! the energy of the solution in the same way: ‖x‖² = ξ + ‖x − x_k‖², ξ = Σ_{i<k} γ_i (r_i, z_i)
//! (the paper of 2005, which shows that this form, unlike xᵀb, does not rest on the
//! orthogonality that rounding destroys).
//!
//! The iteration stops after the first step k ≥ d at which
//!
//! ν ≤ η² ξ,  ν of the last d steps,
//!
//! the criterion of M. Arioli, *A stopping criterion for the conjugate gradient algorithm in a
//! finite element method framework*, Numer. Math. 97:1–24, 2004, with the energy of the
//! solution in the form above: the error in the energy norm, relative to the energy norm of the
//! solution, is estimated to be no more than η.
//!
//! What ν says, in exact arithmetic: it is the squared error of the iterate d steps back, less
//! that of the last one. It is therefore a lower bound of the first, and close to it when the
//! d steps have taken most of that error away: if they left the share τ of it, then
//! ‖x − x_{k−d}‖² = ν / (1 − τ), and the iterate that is returned, the last, has
//! ‖x − x_k‖² = τ ν / (1 − τ). No bound follows without knowing τ; an iteration that hardly
//! moves for d steps is stopped too early by any such estimate (the paper of 2005, section
//! 5.1). The preconditioner is there to keep τ small.
//!
//! In floating point the identity is not exact, and ν is no bound any more. Where
//! ε (n + c) κ(K) ≪ 1 and ε n² κ(M) ≪ 1 (ε the rounding unit, n the unknowns, c = h √n for
//! at most h entries in a row of K, κ the condition numbers of K and of the preconditioner M),
//! it holds, to the first order in ε, with two more terms,
//!
//! ‖x − x_j‖² − ‖x − x_{j+d}‖² = ν + ν E₁ + ‖x − x_j‖ E₂,
//!
//! |E₁| bounded by ε max(κ(K), κ(M) √κ(K)) and |E₂| by ε √κ(K) |K|^½ (|x| + max |x_i|), each
//! times a polynomial of small degree in n and d. Here |E| is an absolute value, |x| and
//! |x_i| are the Euclidean norms of the solution and of the iterates, the largest of them
//! taken, and |K| is the largest eigenvalue of K (Theorem 4.4 of the preprint of the paper of
//! 2005, of 15 September 2004; without a preconditioner, Theorem 10.1 of the paper of 2002).
//! The signs of the two terms are not known, so there ν is an estimate of the squared error
//! d steps back and not a lower bound of it: a good one where the d steps took most of that
//! error away, as above, and while its energy norm ‖x − x_j‖ is much larger than |E₂|. Two
//! things are not shown here. The conditions are not checked: the condition number of a
//! system is not known when it is solved. And the theorem is proved for a preconditioner that
//! is applied through its triangular factors, which the sum of solves of [`crate::schwarz`]
//! is not.
//!
//! Where the error is not well above |E₂| the theorem says nothing of ν. Apart from the
//! estimate, the iteration also ends, as solved, once (r, z) has fallen to the square of
//! `f64::EPSILON` times what it was at the start: the residual, in the norm of M⁻¹, at the
//! rounding of the right-hand side.
//!
//! # Determinism
//! The sums run in the order of the unknowns on one thread; the products with K and M⁻¹ are
//! the caller's. Loads that differ by a power of two give solutions that differ by it, bit for
//! bit: the right-hand side is brought to the order of one before the first step.

use crate::dense::dot;
use crate::{Error, Result};

/// The steps the error estimate looks back, d of the module's head: the value Arioli takes
/// from Golub and Meurant 1997 (section 3 of the report RAL-TR-2002-034).
pub(crate) const DELAY: usize = 10;

/// How an iteration ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Run {
    /// The steps taken.
    pub steps: usize,
    /// The estimate ν / ξ of the module's head at the last step: of the square of the error in
    /// the energy norm, [`DELAY`] steps before the last, relative to the energy found (ξ). 1
    /// while fewer steps than that were taken, and 0 where the residual fell to the rounding
    /// of the right-hand side.
    pub error: f64,
    /// Whether it stopped for its tolerance; otherwise the steps allowed were used up.
    pub settled: bool,
}

/// Solve K x = `b` from x = 0: `product(p, q)` writes q = K p, `precondition(r, z)` writes
/// z = M⁻¹ r, both symmetric and positive definite. The iteration stops when the error
/// estimate of the module's head is no more than `tolerance` (η², a number from 0 to 1) or
/// the residual is at its rounding, and after `most` steps at the latest ([`Run::settled`]
/// says which).
///
/// Fails with [`Error::Singular`] when a step shows that K or M⁻¹ is not positive definite,
/// with [`Error::Invalid`] when `b` is not finite, and as cancelled ([`Error::is_cancelled`])
/// when the command is, which is asked before every step.
pub(crate) fn solve(
    b: &[f64],
    product: &mut dyn FnMut(&[f64], &mut [f64]),
    precondition: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<()>,
    tolerance: f64,
    most: usize,
) -> Result<(Vec<f64>, Run)> {
    let n = b.len();
    let mut x = vec![0.0; n];
    // The right-hand side at the order of one: a power of two, which changes no digit.
    let largest = b.iter().fold(0.0f64, |largest, value| largest.max(value.abs()));
    if !largest.is_finite() || b.iter().any(|value| value.is_nan()) {
        return Err(Error::Invalid("the loads of the system are not finite".into()));
    }
    if largest == 0.0 {
        return Ok((x, Run { steps: 0, error: 0.0, settled: true }));
    }
    let exponent = libm::ilogb(largest);
    let mut r: Vec<f64> = b.iter().map(|value| libm::scalbn(*value, -exponent)).collect();
    let (mut z, mut q) = (vec![0.0; n], vec![0.0; n]);
    precondition(&r, &mut z)?;
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let rounding = f64::EPSILON * f64::EPSILON * rz;
    // γ_i (r_i, z_i) of the last DELAY steps, and of all of them.
    let mut last = [0.0f64; DELAY];
    let mut energy = 0.0;
    let mut run = Run { steps: 0, error: 1.0, settled: false };
    loop {
        // What the last step left is looked at before the steps allowed are counted: an
        // iteration that ends on its last step has settled.
        if !(rz >= 0.0 && rz.is_finite()) {
            return Err(Error::singular("the iteration's preconditioner is not positive"));
        }
        if rz <= rounding {
            // The residual is at the rounding of the right-hand side: x is the solution as far
            // as it can be computed.
            run = Run { error: 0.0, settled: true, ..run };
            break;
        }
        if run.steps >= most {
            break;
        }
        fieldcraft_model::progress::check()?;
        product(&p, &mut q);
        let curvature = dot(&p, &q);
        if !(curvature > 0.0 && curvature.is_finite()) {
            return Err(Error::singular("a direction of the iteration has no stiffness"));
        }
        let gamma = rz / curvature;
        for ((x, r), (p, q)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&q)) {
            *x += gamma * p;
            *r -= gamma * q;
        }
        if let Some(slot) = last.get_mut(run.steps % DELAY) {
            *slot = gamma * rz;
        }
        energy += gamma * rz;
        run.steps += 1;
        if run.steps >= DELAY {
            // ν / ξ: what is reported is what decides.
            run.error = last.iter().sum::<f64>() / energy;
            if run.error <= tolerance {
                run.settled = true;
                break;
            }
        }
        precondition(&r, &mut z)?;
        let next = dot(&r, &z);
        let delta = next / rz;
        for (p, z) in p.iter_mut().zip(&z) {
            *p = z + delta * *p;
        }
        rz = next;
    }
    for value in &mut x {
        *value = libm::scalbn(*value, exponent);
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(Error::singular("the iteration's solution is not finite"));
    }
    Ok((x, run))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed;

    /// A matrix of our own, symmetric and positive definite, whose entries spread over four
    /// decades: springs of growing stiffness in a row, each unknown also tied to the one three
    /// further on and held by a spring as stiff as the one to its neighbour. Scaled by its
    /// diagonal it is the unit matrix less one whose rows sum to two thirds or a little more,
    /// so the iteration with the diagonal takes most of the error away in a few steps.
    fn matrix(n: usize) -> Vec<Vec<f64>> {
        let mut k = vec![vec![0.0f64; n]; n];
        let mut spring = |i: usize, j: usize, stiffness: f64| {
            k[i][i] += stiffness;
            k[j][j] += stiffness;
            k[i][j] -= stiffness;
            k[j][i] -= stiffness;
        };
        for i in 0..n - 1 {
            spring(i, i + 1, libm::pow(10.0, 4.0 * i as f64 / n as f64));
        }
        for i in 0..n - 3 {
            spring(i, i + 3, 0.5);
        }
        for i in 0..n {
            k[i][i] += libm::pow(10.0, 4.0 * i as f64 / n as f64);
        }
        k
    }

    fn times(k: &[Vec<f64>]) -> impl FnMut(&[f64], &mut [f64]) + '_ {
        |p, q| {
            for (row, q) in k.iter().zip(q.iter_mut()) {
                *q = dot(row, p);
            }
        }
    }

    /// The diagonal as the preconditioner.
    fn diagonal(k: &[Vec<f64>]) -> impl FnMut(&[f64], &mut [f64]) -> Result<()> + '_ {
        |r, z| {
            for (i, (r, z)) in r.iter().zip(z.iter_mut()).enumerate() {
                *z = r / k[i][i];
            }
            Ok(())
        }
    }

    /// The solution by a dense factorization, and the square of its energy norm.
    fn exact(k: &[Vec<f64>], b: &[f64]) -> (Vec<f64>, f64) {
        let n = b.len();
        let mut l: Vec<f64> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).map(|(i, j)| k[i][j]).collect();
        assert!(packed::cholesky(&mut l, n, 0.0));
        let mut x = b.to_vec();
        packed::solve(&l, &mut x);
        let energy = dot(&x, b);
        (x, energy)
    }

    fn energy_of(k: &[Vec<f64>], e: &[f64]) -> f64 {
        let mut q = vec![0.0; e.len()];
        times(k)(e, &mut q);
        dot(e, &q)
    }

    fn load(n: usize) -> Vec<f64> {
        (0..n).map(|i| libm::sin(1.0 + 0.7 * i as f64)).collect()
    }

    /// No preconditioner: z = r.
    fn plain(r: &[f64], z: &mut [f64]) -> Result<()> {
        z.copy_from_slice(r);
        Ok(())
    }

    /// The estimate is what the papers say it is: the squared error of the iterate DELAY steps
    /// before the last less that of the last, over the energy the steps have found, which is
    /// the solution's less the last error.
    #[test]
    fn the_estimate_is_the_error_the_last_steps_took_away() {
        let n = 120;
        let k = matrix(n);
        let b = load(n);
        let (x, energy) = exact(&k, &b);
        let error = |found: &[f64]| energy_of(&k, &found.iter().zip(&x).map(|(a, b)| a - b).collect::<Vec<f64>>());
        for tolerance in [1e-2, 1e-4, 1e-6] {
            let (last, run) = solve(&b, &mut times(&k), &mut diagonal(&k), tolerance, n * n).unwrap();
            assert!(run.settled && run.steps >= DELAY && run.error <= tolerance, "{run:?}");
            // The iterate DELAY steps back: the same steps again, stopped there.
            let (before, short) = solve(&b, &mut times(&k), &mut diagonal(&k), 0.0, run.steps - DELAY).unwrap();
            assert!(!short.settled && short.steps == run.steps - DELAY);
            let (was, is) = (error(&before), error(&last));
            let estimate = run.error * (energy - is);
            assert!((was - is - estimate).abs() <= 1e-6 * was, "{tolerance}: {was} - {is} against {estimate}");
            // On a system this small rounding does not show at the 1e-6 held above: the
            // estimate is below the error DELAY steps back, as in exact arithmetic, and here,
            // where every ten steps take most of the error away, close to it; the last iterate
            // is better than asked for.
            assert!(estimate <= was && estimate >= 0.5 * was, "{tolerance}: {estimate} of {was}");
            assert!(is <= tolerance * energy, "{tolerance}: {is} of {energy}");
        }
    }

    #[test]
    fn loads_scaled_by_a_power_of_two_scale_the_solution_bit_for_bit() {
        let n = 40;
        let k = matrix(n);
        let b = load(n);
        let (x, run) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, 1000).unwrap();
        for exponent in [-900, -31, 7, 900] {
            let scaled: Vec<f64> = b.iter().map(|value| libm::scalbn(*value, exponent)).collect();
            let (found, again) = solve(&scaled, &mut times(&k), &mut diagonal(&k), 1e-8, 1000).unwrap();
            assert_eq!(again, run);
            assert!(found.iter().zip(&x).all(|(a, b)| a.to_bits() == libm::scalbn(*b, exponent).to_bits()), "{exponent}");
        }
    }

    #[test]
    fn what_cannot_be_iterated_on_is_refused_and_what_ends_early_says_so() {
        let n = 30;
        let k = matrix(n);
        let b = load(n);
        // No load: no step, and the solution is nothing.
        let (x, run) = solve(&vec![0.0; n], &mut times(&k), &mut diagonal(&k), 1e-8, 100).unwrap();
        assert!(x.iter().all(|value| *value == 0.0) && run == Run { steps: 0, error: 0.0, settled: true });
        // The steps allowed used up: the iterate so far, and not settled.
        let (_, run) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-12, 4).unwrap();
        assert_eq!(run, Run { steps: 4, error: 1.0, settled: false });
        let (x, run) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-12, 0).unwrap();
        assert!(x.iter().all(|value| *value == 0.0) && run == Run { steps: 0, error: 1.0, settled: false });
        // Cancelled before a step.
        let progress = fieldcraft_model::progress::Progress::new();
        progress.cancel();
        let cancelled = fieldcraft_model::progress::scoped(Some(progress), || solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, 100));
        assert!(matches!(&cancelled, Err(e) if e.is_cancelled()), "{:?}", cancelled.err());
        // Loads that are no numbers.
        for bad in [f64::NAN, f64::INFINITY] {
            let mut b = b.clone();
            b[3] = bad;
            assert!(matches!(solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, 100), Err(Error::Invalid(_))));
        }
        // A matrix with a direction of no stiffness (unit springs in a row that nothing holds,
        // pushed along), one of negative stiffness, and a preconditioner that is not positive.
        let mut free = vec![vec![0.0f64; n]; n];
        for i in 0..n - 1 {
            free[i][i] += 1.0;
            free[i + 1][i + 1] += 1.0;
            free[i][i + 1] -= 1.0;
            free[i + 1][i] -= 1.0;
        }
        let rigid = vec![1.0; n];
        assert!(matches!(solve(&rigid, &mut times(&free), &mut plain, 1e-8, 100), Err(Error::Singular(_))));
        let mut negative = k.clone();
        negative[5][5] = -1.0;
        assert!(matches!(solve(&b, &mut times(&negative), &mut plain, 1e-30, 1000), Err(Error::Singular(_))));
        let mut flipped = |r: &[f64], z: &mut [f64]| {
            z.iter_mut().zip(r).for_each(|(z, r)| *z = -r);
            Ok(())
        };
        assert!(matches!(solve(&b, &mut times(&k), &mut flipped, 1e-8, 100), Err(Error::Singular(_))));
        // A preconditioner that fails.
        let mut failing = |_: &[f64], _: &mut [f64]| Err(Error::Internal("no".into()));
        assert!(matches!(solve(&b, &mut times(&k), &mut failing, 1e-8, 100), Err(Error::Internal(_))));
    }

    /// Fewer unknowns than the estimate looks back: the solution is found in as many steps as
    /// there are unknowns, and the iteration ends when the residual is at its rounding, well
    /// before the estimate has steps enough to look back on.
    #[test]
    fn a_system_smaller_than_the_delay_is_solved() {
        let k = vec![vec![4.0, 1.0, 0.0], vec![1.0, 3.0, 1.0], vec![0.0, 1.0, 2.0]];
        let b = [1.0, -2.0, 0.5];
        let (x, energy) = exact(&k, &b);
        let (found, run) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, 100).unwrap();
        assert!(run.settled && run.steps < DELAY && run.error == 0.0, "{run:?}");
        let error = energy_of(&k, &found.iter().zip(&x).map(|(a, b)| a - b).collect::<Vec<f64>>());
        assert!(error <= 1e-24 * energy, "{error} of {energy}");
        // Allowed no more steps than it took, it has settled all the same, on its last step;
        // with one fewer it has not.
        let (again, last) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, run.steps).unwrap();
        assert!(last == run && again == found, "{last:?} against {run:?}");
        let (_, short) = solve(&b, &mut times(&k), &mut diagonal(&k), 1e-8, run.steps - 1).unwrap();
        assert!(!short.settled && short.steps == run.steps - 1, "{short:?}");
    }
}
