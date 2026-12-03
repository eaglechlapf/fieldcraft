//! The iteration ([`Options::solver`]) at sizes the trunk gate has no time for: a block held
//! at one end and bent by a load on the other, on a grid that cuts it, and a quarter of a tube
//! under pressure, each solved by the factorization and by the iteration.
//!
//! The times are printed, not asserted: they are the machine's (run with `--nocapture`, on the
//! commits to compare). What is asserted is what must hold on every machine: how many steps
//! the iteration takes from one grid and degree to the next, how near its strain energy is to
//! the factorization's, and that a step whose factor does not fit is solved by it.
//! `tests/patch.rs`, `tests/lame.rs` and `tests/bonds.rs` hold it against closed forms in the
//! trunk gate.

mod common;

use std::time::Instant;

use common::{AT_X0, AT_Y0, AT_Z0, INNER, X_HI, X_LO, block, quarter_tube};
use fieldcraft_fcm::{Basis, Error, Load, Material, Options, Solution, Solver, Stats, Support, solve};
use fieldcraft_solver::Limits;

const STEEL: Material = Material { young: 210e9, poisson: 0.3, density: 7850.0 };
const SIZE: [f64; 3] = [0.75, 0.5, 0.25];
/// A grid that no face of the block lies in a plane of.
const OFF_GRID: [f64; 3] = [0.31, 0.62, 0.13];
const SHEAR: f64 = 1e6;
/// The steps the stop of the iteration looks back (`iterative.rs`, d).
const DELAY: usize = 10;

/// The iteration's tolerance η² as the solver takes it: the fictitious stiffness of the step,
/// and no more than the one a step has when none is asked for ([`Options::solver`]).
fn eta2(stats: &Stats) -> f64 {
    stats.fictitious.min(Options::FICTITIOUS)
}

/// A solve and the seconds it took.
fn timed(run: impl FnOnce() -> Result<Solution, Error>) -> (Result<Solution, Error>, f64) {
    let start = Instant::now();
    let solution = run();
    (solution, start.elapsed().as_secs_f64())
}

/// The block, held at x = 0 and sheared along z at its other end.
fn beam(options: &Options) -> (Result<Solution, Error>, f64) {
    let supports = [Support { face: X_LO, fixed: [true; 3], value: [0.0; 3] }];
    let loads = [Load::Traction { face: X_HI, traction: [0.0, 0.0, SHEAR] }];
    timed(|| solve(&block([0.0; 3], SIZE), &STEEL, &supports, &loads, options, &Limits::default()))
}

/// A quarter of a tube under pressure in its bore, sliding in its planes of symmetry.
fn tube(options: &Options) -> (Result<Solution, Error>, f64) {
    let supports = [
        Support { face: AT_X0, fixed: [true, false, false], value: [0.0; 3] },
        Support { face: AT_Y0, fixed: [false, true, false], value: [0.0; 3] },
        Support { face: AT_Z0, fixed: [false, false, true], value: [0.0; 3] },
    ];
    let loads = [Load::Pressure { face: INNER, pressure: 1e7 }];
    timed(|| solve(&quarter_tube(0.1, 0.2, 0.1, 48), &STEEL, &supports, &loads, options, &Limits::default()))
}

/// The steps of an iteration that stopped for its tolerance; anything else fails the test.
fn steps(name: &str, (solution, seconds): (Result<Solution, Error>, f64)) -> usize {
    let solution = solution.unwrap_or_else(|e| panic!("{name}: {e}"));
    let stats = &solution.stats;
    println!(
        "{name}: {} unknowns, {} matrix entries, {} entries of the preconditioner's factors, {} steps, estimate {:.1e}, {seconds:.2} s",
        stats.unknowns, stats.stiffness_entries, stats.factor_entries, stats.iterations, stats.iteration_error
    );
    assert!(stats.iterations > 0 && !stats.refactored && stats.iteration_error <= eta2(stats), "{name}: {stats:?}");
    stats.iterations
}

/// No more steps on one grid or degree than on another, but for the steps the stop looks back.
fn level(name: &str, steps: &[usize]) {
    let (least, most) = (steps.iter().min().copied().unwrap_or(0), steps.iter().max().copied().unwrap_or(0));
    assert!(most <= least + DELAY, "{name}: {steps:?} steps");
}

/// On fitted grids the preconditioner's condition number is bounded whatever the size of the
/// cells and the degree (Pavarino 1993, for a scalar problem), and with it the steps to a
/// tolerance. No such bound is proved on cut cells; this is what holds there: with cells a
/// sixth to a nineteenth of the block's length and a quarter to a sixteenth of the tube's
/// wall, and from degree 2 to 5, the steps stay within the [`DELAY`] of each other.
#[test]
#[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
fn the_steps_do_not_grow_with_the_grid_or_the_degree() {
    let iterate = |degree: usize, cell: f64| Options { degree, offset: OFF_GRID, solver: Solver::Iterate, ..Options::new(cell) };
    let by_grid: Vec<usize> = [0.125, 0.0625, 0.04].map(|cell| steps(&format!("block, degree 3, cell {cell}"), beam(&iterate(3, cell)))).into();
    level("the block by its grid", &by_grid);
    let by_degree: Vec<usize> =
        [2, 3, 4, 5].map(|degree| steps(&format!("block, degree {degree}, cell 0.125"), beam(&iterate(degree, 0.125)))).into();
    level("the block by its degree", &by_degree);
    let tube_by_grid: Vec<usize> = [0.025, 0.0125, 0.00625]
        .map(|cell| steps(&format!("tube, degree 2, cell {cell}"), tube(&Options { degree: 2, solver: Solver::Iterate, ..Options::new(cell) })))
        .into();
    level("the tube by its grid", &tube_by_grid);
    let all: Vec<usize> = by_grid.into_iter().chain(by_degree).chain(tube_by_grid).collect();
    level("all of them", &all);
}

/// Both paths on one step. The iteration starts from zero, so its strain energy is the
/// factorization's less the energy of its error, and the stop estimates that error at no more
/// than η² of the solution's, η² the fictitious stiffness: the two energies are within that
/// of each other, here where the last steps before the stop took most of the error away
/// (`iterative.rs` says why this is not promised).
#[test]
#[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
fn the_iteration_finds_the_energy_of_the_factorization() {
    let cases: [(&str, &dyn Fn(Solver) -> (Result<Solution, Error>, f64)); 3] = [
        ("block, degree 3, cell 0.04", &|solver| beam(&Options { degree: 3, offset: OFF_GRID, solver, ..Options::new(0.04) })),
        ("block, degree 2, cell 0.04", &|solver| beam(&Options { degree: 2, offset: OFF_GRID, solver, ..Options::new(0.04) })),
        ("tube, degree 3, cell 0.0125", &|solver| tube(&Options { degree: 3, solver, ..Options::new(0.0125) })),
    ];
    for (name, run) in cases {
        let (factored, direct) = run(Solver::Factor);
        let factored = factored.unwrap_or_else(|e| panic!("{name}, factored: {e}"));
        let (iterated, iteration) = run(Solver::Iterate);
        let iterated = iterated.unwrap_or_else(|e| panic!("{name}, iterated: {e}"));
        let (f, i) = (&factored.stats, &iterated.stats);
        let apart = (factored.strain_energy - iterated.strain_energy) / factored.strain_energy;
        println!(
            "{name}: {} unknowns; factored {} entries, {direct:.2} s; iterated {} entries, {} steps, {iteration:.2} s; energies {apart:.1e} apart",
            f.unknowns, f.factor_entries, i.factor_entries, i.iterations
        );
        assert!(f.iterations == 0 && i.iterations > 0 && !i.refactored, "{name}: {f:?}, {i:?}");
        assert_eq!((f.unknowns, f.stiffness_entries, f.fictitious), (i.unknowns, i.stiffness_entries, i.fictitious), "{name}");
        assert!(i.factor_entries < f.factor_entries, "{name}: the preconditioner's factors are no smaller than the factor");
        assert!(apart.abs() <= eta2(i), "{name}: the strain energies are {apart:.1e} apart");
    }
}

/// A step whose factor does not fit the limit FieldCraft ships with: refused when it must be
/// factored, and solved by the iteration when the choice is left open. The load arrives at
/// the support to η, the iteration's tolerance, and the result is that of the iteration asked
/// for by name.
#[test]
#[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
fn a_step_whose_factor_does_not_fit_is_iterated_on() {
    let options = Options { degree: 3, offset: OFF_GRID, ..Options::new(0.031) };
    let (refused, seconds) = beam(&Options { solver: Solver::Factor, ..options });
    println!("factored: refused after {seconds:.2} s");
    assert!(matches!(&refused, Err(Error::Limit(message)) if message.contains("factor")), "{:?}", refused.map(|solution| solution.stats));
    let (open, seconds) = beam(&options);
    let open = open.unwrap_or_else(|e| panic!("left open: {e}"));
    let stats = &open.stats;
    println!("left open: {} unknowns, {} steps, estimate {:.1e}, {seconds:.2} s", stats.unknowns, stats.iterations, stats.iteration_error);
    assert!(stats.iterations > 0 && !stats.refactored && stats.iteration_error <= eta2(stats), "{stats:?}");
    let load = SHEAR * SIZE[1] * SIZE[2];
    let reaction = open.reactions.iter().find(|reaction| reaction.face == X_LO).map(|reaction| reaction.force).unwrap();
    let near = eta2(stats).sqrt() * load;
    assert!(
        reaction[0].abs() < near && reaction[1].abs() < near && (reaction[2] + load).abs() < near,
        "the reaction is {reaction:?}, the load {load}"
    );
    let (asked, _) = beam(&Options { solver: Solver::Iterate, ..options });
    let asked = asked.unwrap_or_else(|e| panic!("iterated: {e}"));
    assert!(asked.stats == open.stats && asked.strain_energy.to_bits() == open.strain_energy.to_bits());
}

/// Where the iteration takes more steps, each step solved by both paths: a plate in cells
/// many times its thickness, whose bending the linear functions of the grid carry badly; a
/// nearly incompressible material; cells divided at the bore of a tube, where a function
/// beside divided cells reaches more elements than a block around a vertex holds; and the
/// trunk space, which takes no more than the tensor space on the same step. Three things are
/// held. The iteration says how it went: it stopped for its tolerance, or it gave way to the
/// factorization (the plate fifty times thinner than its cells does, at both degrees). The
/// strain energies of the two paths are within η of each other, the iteration's tolerance in
/// the energy norm, and no nearer is asked:
/// these systems are badly conditioned, and nearer than that the factorization's energy is
/// its own rounding (a plate that gives way is factored both ways, whole and with the
/// elements' own unknowns taken out, and the two energies differ; the iteration's energy
/// comes out above the factorization's in places, which from a start at zero it cannot be).
/// `the_iteration_finds_the_energy_of_the_factorization` holds well conditioned steps to
/// η². And the steps do grow as said, by more than the [`DELAY`]: when a coarse level that
/// suits thin walls makes that untrue, this test and the docs that say so change together.
#[test]
#[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
fn where_the_iteration_takes_more_steps() {
    let limits = Limits::default();
    let supports = [Support { face: X_LO, fixed: [true; 3], value: [0.0; 3] }];
    let loads = [Load::Traction { face: X_HI, traction: [0.0, 0.0, SHEAR] }];
    // The steps, and whether the iteration gave way.
    let both = |name: &str, run: &dyn Fn(Solver) -> Result<Solution, Error>| {
        let (factored, direct) = timed(|| run(Solver::Factor));
        let factored = factored.unwrap_or_else(|e| panic!("{name}, factored: {e}"));
        let (iterated, iteration) = timed(|| run(Solver::Iterate));
        let iterated = iterated.unwrap_or_else(|e| panic!("{name}, iterated: {e}"));
        let stats = &iterated.stats;
        let short = (factored.strain_energy - iterated.strain_energy) / factored.strain_energy;
        println!(
            "{name}: {} unknowns; factored {direct:.2} s; iterated {} steps, estimate {:.1e}, refactored {}, {iteration:.2} s; energy short by {short:.1e}",
            stats.unknowns, stats.iterations, stats.iteration_error, stats.refactored
        );
        assert!(stats.iterations > 0 && stats.refactored == (stats.iteration_error > eta2(stats)), "{name}: {stats:?}");
        assert_eq!((stats.unknowns, stats.fictitious), (factored.stats.unknowns, factored.stats.fictitious), "{name}");
        assert!(short.abs() <= eta2(stats).sqrt(), "{name}: the strain energy is short by {short:.1e}");
        (stats.iterations, stats.refactored)
    };
    // A plate in bending, in cells 2.5, 10 and 50 times its thickness.
    let plate = |thickness: f64, degree: usize| {
        let surface = block([0.0; 3], [0.5, 0.5, thickness]);
        both(&format!("plate {thickness} thick, degree {degree}"), &|solver| {
            let options = Options { degree, solver, offset: [0.0, 0.0, 0.37], ..Options::new(0.05) };
            solve(&surface, &STEEL, &supports, &loads, &options, &limits)
        })
    };
    let thick = [plate(0.02, 2), plate(0.02, 3)];
    plate(0.005, 2);
    let thinner = plate(0.005, 3);
    let thin = [plate(0.001, 2), plate(0.001, 3)];
    assert!(thick.iter().all(|(_, refactored)| !refactored) && thin.iter().all(|(_, refactored)| *refactored), "{thick:?}, {thin:?}");
    assert!(!thinner.1 && thinner.0 > thick[1].0 + DELAY, "{thick:?}, {thinner:?}");
    // Nearly incompressible.
    let surface = block([0.0; 3], SIZE);
    let [soft, nearly] = [0.49, 0.4999].map(|poisson| {
        let rubber = Material { young: 1e7, poisson, density: 1000.0 };
        both(&format!("Poisson's ratio {poisson}"), &|solver| {
            let options = Options { degree: 3, solver, offset: OFF_GRID, ..Options::new(0.0625) };
            solve(&surface, &rubber, &supports, &loads, &options, &limits)
        })
    });
    assert!(!soft.1 && !nearly.1 && nearly.0 > soft.0 + DELAY, "{soft:?}, {nearly:?}");
    // The tube on cells of one size, and on cells twice as large divided twice at its
    // bore.
    let even = both("tube, degree 2, cells of one size", &|solver| tube(&Options { degree: 2, solver, ..Options::new(0.025) }).0);
    let divided = both("tube, degree 2, two levels", &|solver| tube(&Options { degree: 2, solver, refine: 2, ..Options::new(0.05) }).0);
    both("tube, degree 3, two levels", &|solver| tube(&Options { degree: 3, solver, refine: 2, ..Options::new(0.05) }).0);
    assert!(!even.1 && !divided.1 && divided.0 > even.0 + DELAY, "{even:?}, {divided:?}");
    // The trunk space, beside the tensor space on the same step.
    let block = |name: &str, degree: usize, basis: Basis| {
        both(name, &|solver| {
            let options = Options { degree, solver, basis, offset: OFF_GRID, ..Options::new(0.0625) };
            solve(&surface, &STEEL, &supports, &loads, &options, &limits)
        })
    };
    let tensor = block("tensor space, degree 3", 3, Basis::Tensor);
    for degree in [3, 5] {
        let trunk = block(&format!("trunk space, degree {degree}"), degree, Basis::Trunk);
        assert!(!tensor.1 && !trunk.1 && trunk.0 <= tensor.0 + DELAY, "degree {degree}: {tensor:?}, {trunk:?}");
    }
}
