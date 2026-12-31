// het.cpp (v55) -- homological edge trimming (HET) for flag filtrations, windowed / packed bitset rows.
//
// v55: het.cpp is v49's still.  Measured on every input kind and left out (no gain beyond the noise): cells of 4096
// points (v39: 8192; trimming 0.90-1.19x, peak memory 723 -> 1017 MB at 3x10^5 points), the ready cell with the
// longest chain of work after it first (1.04-1.21x), a vectorised weight lookup for sparse rows (0.96-1.04x), the
// setup's loops on threads from 2^16 edges (v44: 2^18; mid-size inputs 0.95-1.05x, 0.99 on average).
//
// v54: het.cpp is v49's still; the engine's top dimension walks shorter memory paths on dense inputs (see fph.cpp).
//
// v53: het.cpp is v49's still; the engine's dimension 1 runs on two threads as its top dimension (see fph.cpp).
//
// v52: het.cpp is v49's still; the engine's top dimension enumerates its births on a second thread (see fph.cpp).
//
// v51: het.cpp is v49's still; the engine's top dimension enumerates faster (see fph.cpp).
//
// v50: het.cpp is v49's (the trimming is unchanged; the engine got dense annotations, see fph.cpp).  Measured for the
// next criteria: (1) a lower bound for any exact method that keeps a subset of the edges: every finite positive
// endpoint of a bar is the value of one edge, which must be kept.  Kept edges / that bound: torus 10^5 1.90, mixture
// 2.08, cube R^3 2.61, cube R^4 2.75, Gaussian R^10 2.38, random distances 300 1.62, S^5 3000 (H5) 3.71, O(3) 1024
// 4.50.  (2) The kept set is a fixed point of the per-edge criterion: trimming the kept edges again removes 0.0003%
// (torus) to 0.15% (cube R^3) more.  (3) Window rows with local indices chosen per edge (v49's 0.85x on R^10): after
// v49's local path the pure layouts differ by 8% on R^10 2x10^4 and the other way on R^10 5x10^4 and R^4 10^5; left out.
//
// v49: v48's next steps.  (1) Inputs that are not 2-3-coordinate clouds (distance matrices, clouds in R^4..R^10):
// their kept edges are not certificates that fail but links that are not acyclic: of 300 kept edges of a Gaussian
// cloud in R^10 (2x10^4 points), 154 have a static link that is not acyclic and the other 146 become disconnected or
// cyclic through later kept edges; none is acyclic at all times.  So the time, not the count, is what can change:
// counted per phase (1 thread), the event phase's setup takes 21-38% (most of it the members' kept rows and the
// kept edges' values) and the static attachments 21-73%.  The local path (packed rows) now walks a member's packed
// row chunk by chunk (its entry, mask and rank once per chunk, only its stored words; l_fill, l_cover), makes only
// the part of a member's KB row above it when the events list the kept edges inside F (l_oac_events), and reads the
// kept edges' values after that scan with their rows' entries prefetched (one miss after another was 12% of the R^10
// cloud's trimming): R^10 0.84x, R^4 10^5 0.95x, the same decisions.  Tried and left out: prefetching the members'
// rows (no gain), an adaptive skip of the event phase where it rarely succeeds (R^10 0.88x, the others not faster
// and more kept edges), a k-d tree order for R^10 (slower than RCM), window rows with local indices chosen per edge
// (R^10 0.85x, but the two paths' contexts differ in state across edges, so the decisions followed the thread count).
// (2) SortedPoints::build: bounds, keys and the copy on threads, a stable radix sort of the keys (v48: a comparison
// sort through the keys), the Morton bits by one PDEP (v48: a loop of 21 steps per axis, in 27 neighbours per cell),
// the neighbour cells through a bitmap of the occupied cells in row-major order with a rank per word (v48: a binary
// search each), on threads, counted then written (no 27 slots per cell): 10^6 points 0.90 -> 0.44-0.51 s (1 thread),
// 0.29-0.32 s (2), 10^5 0.09 -> 0.028 s; the order alone (het_points_order, het_points_order2 on threads) 0.05 s at
// 10^6; the same order, rows and stencils.  (3) het_trim_points_cells stamps the grid cells of a subproblem's vertices and
// skips the others' points when it makes the subproblem (SortedPoints::row_if); with (2) the cells without an edge
// list are within -4% .. +4% of the spatial edge list at 3x10^5 points (peak memory 30-58% lower), so hetph uses them
// from 2^18 points (v48: 2^19).
//
// v48: the coordinates kept.  (1) Geometric apexes (the spindle lemma): an edge ab of length s has its link at time s
// inside the lens B(a, s) n B(b, s), whose rim is the circle of radius R = (sqrt 3 / 2) s about the midpoint; the
// lens point farthest from a point z lies on the rim (|t| < s / 2), so a data point z with (rho + R)^2 + t^2 < s^2
// (t along ab from the midpoint, rho across) is joined to the whole link by edges shorter than s, and the link is a
// cone on z without reading a B row.  het_geo_hints picks the point of largest margin around the midpoint (the apex
// hints' grid, float SIMD), checks it in double relative to a (margin 1e-9) and sets bit 2^30 (HET_GEO) on its hint;
// static_check returns S_CONE on that bit.  In cells the bit is dropped when an earlier cell removed an edge between z
// and the subproblem shorter than s (rmin, computed only when some hint carries the bit).  Exact (6x10^4 edges
// checked by brute force), but finding the apexes costs 85-97 ns per edge on 2 threads, more than the cells save
// (1.05-1.07x); dense one passes 0.78-0.89x.  Opt-in (hetpy.geo_hints).  (2) SortedPoints: the points renumbered by
// the Morton key of their grid cell (side thr, the three axes of largest spread, any d), the coordinates copied in
// that order; a point's row comes out sorted from the rest of its cell and the neighbour cells of larger key (no
// per-row sort), the distances as pdist_euclid bit for bit (AVX2, no FMA).  het_points_sorted_count / _fill: the edge
// list of X[perm], 2.9-4.5x faster than het_points_count / _fill, which read every candidate's coordinates by index (a
// cache miss each in a shuffled cloud).  hetph renumbers every point cloud this way (the diagrams do not depend on the
// numbering), which also makes the cells' subproblems faster to gather.  (3) het_trim_points_cells: the cell-by-cell
// trimming without an edge list.  Every pass of het_trim_cells_impl over the edge list is a pass over the pairs (the
// counts, the cross matrix, the boundary vertices; the cells' adjacency and the flood matrix from the boundary
// vertices' pairs); a subproblem is built from its points' pairs in the edge list's order; an edge owned by a finished
// cell is present iff it is in that cell's hash table of kept edges (no M-byte alive array).  Without hints the kept
// edges equal het_trim_cells_impl's bit for bit; with hints (made per subproblem) the diagrams are equal.  No array of
// the edges' size: Gaussian mixture 10^6, peak 2875 -> 1976 MB end to end, 0.85x v47's time; hetph's default from
// 2^19 points.  (4) het_relabel_edges (a graph renumbered by its cells, for inputs without coordinates) was slower
// (1.03-1.07x) and is a function only.  The trimming core is v47's: the same edges give the same decisions.
//
// v47: v46's next steps.  (1) The 2-thread one pass of dense clouds: stack samples of the sequential pass (an
// in-process SIGPROF sampler) put a quarter of its time on one store, the removal's bit in c.B: with walkers nothing
// in that pass reads a cone's B rows, so the two words an edge's removal (or its move to KB) changes were cold misses.
// They are prefetched 4 places ahead now (pf_drop1/pf_drop2), as are a walker's catch-up drops over the blocks of the
// others (16 ahead), and the late joiners of a wide range (over 32 words) are found through KBnz (only the KB words
// that hold a kept edge: a vertex keeps a dozen edges of its hundreds).  Dense cube R^3 3x10^4 (degree 435), 2
// threads: 0.85x v46's trimming, 1 thread 0.94-0.99x; its 2-thread speedup 1.38 -> 1.60 (the whole trimming, the
// setup and the hints included).  (2) The flood merges are undone when they lengthen the cells' schedule, simulated as
// the scheduler runs it for 2 threads, over 1.10 times (HET_CELL_SCHED): v46's merges made two Gaussian blobs of sigma
// 0.1 (3x10^5 points) two dense cores that ran one after the other on one thread each, 1.36x slower than without the
// merges; now 0.71x v46 there.  Wider blobs still lose 5-12% to the merges (the simulation does not see that their
// merged cores cost more per edge); narrow blobs keep their 5-13%, the 10^6 mixture its 7%.  (3) The size thresholds
// replaced by their measured causes: apex hints for the rows of degree 96 or more when H2 or higher is asked for, at
// any size (a hint costs 53-63 ns per edge to make, and saves 14 ns per edge at degree 30, 55 at 86, 64-87 at 102,
// 148 at 144); a large cell no longer sends the input to the one pass from 2^18 points (v46: 2^19), since the one
// pass's time per edge grows with n (0.52, 0.86, 1.31 us at 10^5, 3x10^5, 6x10^5 points of the mixture, one thread)
// while the large cell's subproblem stays near its own points.
//
// v46: v45's next steps.  (1) The flood merging of cells is on by default (HET_CELL_FLOOD=6), behind a contrast gate:
// j joins i only if the merged cell's mean degree is at least 1.25 times the mean degree of its neighbours, weighted by
// the edges between them (HET_CELL_CONTRAST; 0: no gate).  A cluster's core grows outward through cells less dense
// than it (the 10^6 mixture's merges at 1.26-2.41); a uniform cloud's cells are as dense as their neighbours (its
// merges without the gate at 0.95-1.02): the gate keeps the merges that made the 10^6 mixture's second cluster whole
// and makes none on uniform clouds (blobs 3x10^5 0.92-0.98x of no merging; cube R^3 10^5 at degree 140 merged whole
// without the gate, 1.33x).  (2) A large cell (a quarter of the edge ends or more, HET_CELL_SCAN) reads its subproblem
// from the edges themselves into arrays of the exact size, frees its endpoints and hints as soon as its trimming has
// read them (het_trim_impl's inputs_read) and the rest after it; the edges by vertex (CSR) are made only when another
// cell first needs them.  The 10^6 mixture as cells peaks at 2875 MB (v45: 3560 MB; the one pass 3085 MB), so from
// 2^19 points on a large cell no longer sends the input to the one pass (HET_CELLS_BIG_N): 0.90x the one pass there (2
// threads, hints on v46's rule).  (3) Apex hints for every row (het_mid_hints2, given the top degree) when H2 or higher
// is asked for on 2^21 edges or more: 0.82-0.98x the trimming on middling and dense clouds (smaller inputs keep v42's
// rule: their sparse rows lose).  Studied, no change: the 2-thread critical path (this VM's two vCPUs scale 1.9-2.0x on
// independent work; v46's trimming 1.40-1.81x).
//
// v45: v44's three next steps.  (1) The sequential pass's dynamic part (the critical path at 2 threads and more on
// dense inputs) reads less, with the same decisions and counts: a static part that failed or gave up while degrees
// above 1 are asked is kept at once (v44 made the link and the late joiners first, then kept it); an empty static link
// with H0 asked collects the late joiners only (they decide which count; no link); the late joiners' scan reads B only
// where KB has a bit at a or b, and a cold scan (a cone's or an empty link's) tests KB first, four words at a time;
// every joiner records which of its two edges are kept, so its join time reads those values only (late_kf); the
// events' list of kept edges in a link reads only the KB words that hold one (KBnz, a bit per KB word, windows rows);
// an overlay copies only its row's words inside the link's range; the walker loop skips the B-row prefetches of
// positions taking a short way.  KBnz and the KB-first test only on rows of more than 64 words (they cost 2-5% on
// small inputs).  Trimming 0.97-1.00x v44 at 1 thread (these switches off: 1.02-1.04x), within the noise at 2 threads
// (callgrind: 0.5-1.3% more instructions; the gain is in the memory reads).  Not done: the cone checks handed to the
// walkers (they would need the kept edges as of each position, an epoch per KB word; at 2 threads the work is the
// same).  (2) The hybrid's probe: its out-of-order segment took the static parts from the walkers' ring, as the pass
// does only while the ring holds them; it is now judged with the walkers' static cost added back beyond the ring
// (hy.next; v44 switched the dense cube 3x10^4 to the pass at 22% now and then).  (3) Cells merged by their flood
// (het_trim_cells): a cell's subproblem holds its sparser neighbours' border edges fixed, and in a dense cluster cut
// into a core and outer cells by the ratio rule they flood the core's links; with HET_CELL_FLOOD=t a cell joins its
// denser neighbour while that flood, weighted by the neighbour's degree, is over t times the merged cell's work.  Off
// by default: it helps a cluster's core (the Gaussian mixture 10^6 run as cells, HET_CELLS_BIG=1: 0.90x the one pass
// with t = 6, 0.99x without) but uniform clouds flood their cells as much, and merging them cost up to 1.36x.  The
// mixture's large cell stays the one pass (as cells: 3560 MB peak against 3085 MB), now checked before the arrays of
// size M; the cells' adjacency comes from the edges between cells (v44: every vertex's edges).  Studied and
// dropped: a second apex hint (the second nearest point to the middle was an apex for 11-37% of the edges whose first
// hint missed; the candidate list found one for 66-76%), and picking the ready cell with the most work behind it (no
// change).
//
// v44: the setup on several threads.  At 2 threads the setup before the main loop (the sort of the edges by value, the
// relabelling, the rows with their values, the windows, the bitsets, the nearest neighbours) had become 19-30% of the
// trimming, all on one thread.  Now the edges' radix sort counts and scatters by slices (stable: by digit, then slice),
// the relabelling and the rows go by slices of the edges or by ranges of vertices (a vertex's entries in edge order),
// the degrees, largest values and nearest neighbours are read from the rows while they are in edge order (the same
// insertion order, so the same ties), the windows and the bitsets from the sorted rows, long rows (128 entries and up)
// are sorted by bytes (LSD, stable), B and KB are zeroed side by side and het_mid_hints makes its levels side by side
// (their arrays allocated on the calling thread: made whole on the threads, the levels left their memory in the
// threads' malloc arenas and the 3x10^5 mixture's trimming peak rose by 36 MB).  The arrays are the same for any number
// of threads (HET_SETUP_SERIAL=1: one).  Trimming 0.81-0.91x v43 at 2 threads, 0.87-0.92x at 1 (with the fix below).
// Fixed: the dynamic part's apex candidates (central) are the static part's apex (or best covering candidate) and its
// second candidate in every mode.  The walkers hand over just these two (v34); one thread and the out-of-order pass
// took their whole list (and rebuilt it with pick_candidates when a fast cone failed late), so a walker segment could
// decide an edge otherwise (v36's "two left"), and as the hybrid picks its segments by the clock, one input could give
// two answers at the same thread count (test_setup.py's repeated edges: 1 edge of 694222, in about half the runs).  Now
// the decisions are one thread's in every mode, with give-ups too (test_hyb.py 434/434, was 426/434).
//
// v43: the fused test for the hints.  v42's hint is the first apex candidate of both candidate lists (the small links'
// and pick_candidates' for links of more than pick_max members), so an apex hint is the answer whatever the size of the
// link, and the fused test (v28: the link checked against one candidate in one pass over the rows, without storing or
// counting it) now takes every edge whose hint is in its link, with no limit on the hint's degree and under a switch of
// its own (fused_h_on, 60% of the first 1024 tries; HET_FUSED_HINT=0: v42's rule).  v28's limit (the candidate's degree
// under pick_max) stays for the first nearest neighbour, which is not the first candidate of a big link.  Its pass over
// the window rows went word by word, two words a branch: on the hints' wide dense links that was slower than making the
// link and covering it (sphere S^2, degree 500: 1.20x v42), so it is now an OR over chunks of 32 words (vectorised)
// with the candidate's own word alone.  The local path (packed rows) tests the hint before listing the members of a big
// link too.  The same decisions; trimming 0.85-0.97x v42 on the dense clouds.
//
// v42: apex hints.  A dense link's certificate costs most where its first apex candidates (the endpoints' nearest
// neighbours, v27) miss: in the dense cell of a Gaussian mixture (links of at most 256 members) the first one is an
// apex for 40% of the edges, all four for 77%, and the rest go to the slower search and the acyclicity test.  Geometry
// says where the apex is: at scale s every point within 0.13 s of the middle of ab is joined to every point of the lens
// of a and b (its rim is 0.87 s from the middle), and the point nearest the middle was an apex for 77% (the second
// nearest for 10% more).  So for point clouds (2 or 3 coordinates) het_mid_hints finds, for every edge of a dense row,
// the point nearest the middle of its ends (a grid of cells of side thr / 4 to thr / 20 by the row's density, 4 points
// a cell, a vectorised look at the 2^k cells around the middle; rows in Morton order) and het_trim4 / het_trim_cells2
// try it first (it heads the fused test's and the list's candidates).  Any hint is safe: a candidate is used only if it
// is an apex.  Trimming with exact hints: dense cube R^3 0.61x, Gaussian mixture 3x10^5 points 0.68x (1 thread), 0.75x
// (2 threads).  Fixed: the cells' merging (v39) picked a cell below the merge ratio with no neighbour left forever (an
// endless loop).
//
// v41: the row layout for dense rows.  Packed rows (v32) were chosen whenever the windows were wide and packing at
// least halved them; on dense rows (mean degree 250 and up: a Gaussian cluster's core, a cube at a large threshold)
// they are slower than the windows (1.1-1.5x at 1 and 2 threads), because a packed row's link is worked on in local
// rows whose cost grows with the members times the link's words, while dense windows hold few empty words.  Packed
// rows now need a gain of 4.5 x max(1, mean degree / 400) (HET_PACK_GAIN replaces the 4.5; 2 as before when the windows
// would crowd the memory).  This made the merged dense cell of a Gaussian mixture as fast as in the one pass (it was
// 1.48x slower); the cells still do not beat the one pass on mixtures at 2 threads (one cell holds most of the work,
// and at 10^6 points adjacent dense cells flood each other's links), so the big-cell fallback stays (HET_CELLS_BIG
// sets its share, 0.5).  Value bands of the cells (all cells' long edges first) were tried for the mixtures and dropped
// (3-8x the one pass: every band repeats a subproblem's setup).  HET_CYC_DUMP=file writes every edge's certificate
// cycles (one thread; measurements).
//
// v40: the cells of the cell-by-cell trimming from the graph alone (het_graph_cells), for inputs without coordinates
// (a distance matrix, a weighted graph: hetph.flag_persistence).  A skeleton of every vertex's 8 shortest edges
// (thin hop levels, cheap searches), relabelled in breadth-first order; a set is halved at the middle of
// hops(a, x) - hops(b, x) for the best of three pairs of far landmarks (fewest skeleton edges across), as the
// coordinate cells halve at the median of the widest coordinate.  Same cells for any number of threads.  Against
// coordinate cells: as many edges between cells on surfaces (torus 7%), more in a filled cube (14-17% against
// 12-14%), and about 0.2 s per 10^5 points to make (coordinates: 0.01 s); the trimming itself is as fast.
//
// v39: trimming cell by cell (het_trim_cells, het_points_cells; het_trim3: fixed edges).  The one pass costs more per
// edge as the input grows (a 10^4-point piece of a 3x10^5-point cloud trims at about a quarter of the whole cloud's
// cost per edge: the rows' windows and the bitsets grow with n).  Two facts make a local order possible: a removal
// certified on the filtration as it is then preserves PH whatever was done before (the order is free), and the
// certificate of ab reads only edges within N[a] n N[b].  So the points are cut into compact cells; an edge belongs to
// the earlier cell of its ends; a cell's subproblem is its vertices and their neighbours with every present edge among
// them, only its own edges certified (the others fixed).  Cells with no edge between them are independent; the
// reference order (greedy colouring, densest first, by colour) makes the result the same for any number of threads.
// Cells too narrow for their density are merged first (their borders would flood the links with fixed late joiners);
// the one pass when the cells barely help (most edges between cells: high dimension) or when one cell holds more than
// half of the edges after merging (a dense cluster merged whole is as large a problem as the one pass).  A cell runs
// with every free thread when it is most of the work left; the threads in use never exceed T.  HET_CELLS_LOG=1 prints
// one line per cell.  Decisions differ from the one pass (0.0-1% more edges kept), PH does not.
//
// v38: v37's hybrid made walkers first on every graph with 65536+ edges.  On sparse graphs with large bitsets that was
// slower than v36's pass alone (10^5-point tori and spheres, 43-54 MB per bitset) and it held two more copies of B.
// Now a sparse graph (v35's rule) whose bitset takes 32 MB or more runs the pass alone again; smaller ones keep the
// hybrid (the walkers-first gains were all below 24 MB).  Tried on the way (results/sparse_v38.txt) and kept as options:
// the walkers made lazily at a value boundary, where c.B holds exactly the edges at and after the position as a
// walker's copy does (HET_HYB_LAZY=1; HET_HYB_FREE=1 frees them after every out-of-order segment: tests), and a
// pass-first start for sparse graphs with a walker probe (HET_HYB_PASSFIRST=1: making the walkers costs about 3% of the
// run at 10^5 points and the probe's ratio did not tell the inputs apart).  Dropped: the sequential pass without its
// own copy of B (blocks certified inline: walker mode up to 13% slower) and huge pages for the bitsets (no gain).
// HET_HYB_LOG=1 prints the hybrid's segments (cycles per position) without HET_PROF's per-edge timing.
//
// v37: the hybrid of walker mode and the out-of-order pass.  Which mode is faster changes along the order (v36,
// results/tenths_v36.txt): the walkers win while the static parts are large (every thread busy, no dependency tests),
// the pass once the sequential pass is the wall.  walker_mode now runs the order in segments (about M/64 positions,
// ending at value boundaries), each in walker mode or as an out-of-order segment.  A segment of the pass starts with no
// tie group open, the kept edges of the last value in KB and the adaptive counts of [0, lo) from the sequential pass,
// and hands the counts of [0, hi) back (the kept edges of its last tie group moved to KB); the walker threads leave the
// walkers for it and come back.  In the pass an edge whose static part is in the walkers' ring (a value of its own or
// the first edge of a tie group: nothing of its value pending) takes it from there, with the sequential pass's handling
// of the walkers' give-up verdict: it was computed on the edges at and after its position, which is what the edge reads
// when it is certified (a later edge it depends on waits for it).  So the walkers' work ahead is kept, and the pass
// splits the dynamic parts.  Decisions: those of walker mode (one thread's).  The policy (the default with 2+ threads
// and 65536+ edges; HET_HYB=0: v36's choice): walker mode until the sequential pass is the wall (the walkers idle: ring
// full or every block done; at 400000+ edges also when the sequential pass no longer waits for blocks), then a probe:
// one segment out of order, its cycles per position (after every thread joined) against the last walker segment's
// times its trend; up to 1.1 (a first segment of the pass runs 10-20% slower): the pass to the end, else walker mode and
// the next probe 2, 4, 8... segments later (8x after a ratio of 1.5).  A sparse graph (v35's rule) with 400000+ edges
// also probes early, two segments, judged on the second: up to 1.05 the pass to the end.  Schedules (tests,
// measurements): HET_HYB_SEQ=WOOW... (the order cut into that many segments), HET_HYB_AT=f; HET_OOO=1|0 forces a mode.
// The pass without affinity keeps v35's tie-group ring (1024; v36 made it 65536 for all, 4 MB).
//
// v36: (1) affinity in the out-of-order pass.  An edge that would wait for an earlier position in flight on another
// thread is handed to that thread (the owner of the latest such position) and certified there after its own earlier
// positions; the thread that claimed it goes on with the independent edges.  Every thread certifies its items (its two
// chunks and the edges handed to it, a sorted list under its own lock) in increasing position, an edge is handed only
// above the item its new thread works on, and every wait is for an earlier position: the earliest unfinished position
// can always go on.  A handed edge stays in its new thread's list until it is done (the other threads test their
// chunks against those lists as well as against the claims); waits read per-position done flags (AdaptPrefix's ring).
// More than 2 * CH * T positions can now be in flight: a claim never waits (while the ring of done flags is full the
// thread certifies the edges handed to it), the tie-group ring holds as many groups as can be open, and an edge waits
// for all its dependencies.  HET_OOO_WINDOW=k (tests): at most k positions in flight (claims stall all the time).
// On the Gaussian mixture at 10^5 points: 8500 waits -> 8 (8300 edges handed); time within this VM's noise (0-5%
// slower on average), so it is off by default: HET_OOO_AFF=1 turns it on.  (2) Walker mode keeps one thread's give-up verdict for the static attachment: the
// walkers record whether they tried it or gave it up by their own counts, and the sequential pass, which keeps the
// counts of every position in order, marks a tried one unknown when one thread would have given up, and computes
// one the walkers gave up when one thread would try.  Walker decisions = one thread's in 154 of 156 test runs (v35's
// walkers: 137; the two left: the dynamic part starts its events from v34's two candidates, one thread from its list).  (3) HET_OOO_RULE=sample: a rule from a
// sample of the order (dependency share, link size times degree); not the default (no better than a fixed choice on
// new inputs).  HET_PROF=2: wall time per tenth of the order in both modes.  HET_OOO_TRACE=file (debugging): thread
// and start / end sequence of every position of the affinity pass.
//
// v35: (1) the out-of-order pass.  The certificate of e = ab reads only edges with both ends in N[a] n N[b] and changes
// only e, so e and f = xy depend on each other iff a, b, x, y are pairwise adjacent or equal (a symmetric relation;
// edges of a point cloud far apart never do).  For sparse graphs with several threads, every thread certifies whole
// edges (static and dynamic part) on one shared B / KB / Kany; positions are claimed in the order, eight at a time, and
// an edge waits only for earlier positions in flight on other threads that it depends on (tested at the start of each
// chunk on the graph B | KB of that moment, which contains every edge either certificate can read).  Kept edges of a
// tie group stay in B until the group is done, and the edges after it wait for that; the adaptive give-up uses the
// counts of all earlier positions (AdaptPrefix).  So the decisions are those of one thread, for every thread count
// (v34's walkers gave the single-thread ones only in exact mode).  At 10^5 points on 2 threads: 1 wait per ~17000
// edges.  No copies of B (v34: one per thread).  HET_OOO=1|0 forces the pass on / off; HET_OOO_JITTER=k (tests)
// pauses at random.  (2) The fused cone test of v28 masks its candidate's bit instead of clearing it in B for the pass
// (B may be shared).  (3) The contexts read B / KB / Kany through pointers (shared or own).  Walker mode (dense graphs)
// and one thread are v34's code.  Decisions: v34's single-thread decisions (with one thread or the out-of-order pass),
// v34's two-thread decisions in walker mode.
//
// v34: (1) certificates in the link's local indices.  Every certificate works inside one vertex set: the link Cs of
// the edge at its time s (static part), then F = Cs plus the late joiners (dynamic part).  v33 kept every set of a
// certificate as a bitset over the global word range of that set (the windows of the endpoints: hundreds of words at
// 10^6 points) and every step (coverage, sweeps, attachment, events) walked that range.  v34 numbers the members
// 0..m-1 in increasing order, keeps the sets as bitsets of ceil(m/64) words and builds the local rows of the members
// it touches from the packed rows by PEXT on the universe's few global words (an O(1) member map gives the local
// index).  Every choice and every budget charge is v33's (members visited in increasing order; the charges that
// counted global words are computed from the members' words), so the decisions are the same: test_local.py compares
// the two.  The local indices go with the packed rows (wide windows, links spread thin); with the window rows
// (narrow windows, dense links) v33's ranges stay faster, mostly in the sequential pass.  HET_LOCAL=1|0 forces one.
// (2) The fused cone test runs on the link's words after one scan of the two rows (the coverage of its candidate is
// reused when it is not an apex), so it is always on.  (3) Scans: the words stored in both packed rows bit by bit
// over the chunk masks (v33: runs first), the link and late-joiner scans of window rows four words at a time (AVX2),
// weight lookups and member searches without data-dependent branches, the join times of late joiners only when
// needed (the apex of a cone is usually a neighbour of every joiner already).  (4) The rows of the edges 4 and 8
// places ahead in the order (and the apex of a cone with late joiners) are prefetched in the walkers and the
// sequential pass (HET_PREFETCH=0: off).  (5) Memory: the static results live in a ring of 4096 blocks (v33: 9 bytes
// per edge), the keep mask is written in place, the edge keys and value rows are made without the pk0 array and the
// per-row sort copies, and the per-vertex lists of kept edges (unread since v25) are gone: cube R^3 at 10^6 points,
// peak of the trimming 4.14 -> 3.25 GB.  HET_PROF also prints how the sequential pass spends its time.
//
// v32: (1) packed rows.  A row of the trimming bitsets stores only its words that hold neighbours (gaps of one word
// between them stored too), in order; a shared index per 64-word chunk of the row's window (mask of the stored words,
// rank of the first) finds a word in O(1) and lets two rows be intersected chunk by chunk.  B, KB, every walker's
// copy of B and the overlay rows share the index and differ only in their payloads.  At 100000-300000 points 83-95%
// of a window's words are zero and the stored words do not grow with n: torus 300000 120.7 -> 12.6 words per vertex,
// cube R^3 300000 354.7 -> 20.2 (at 10^6 points the torus windows are 222 words, the packed rows 12.5).  (2) Two row
// layouts, each compiled on its own (Ctx<packed>): the windows of v31 when they are narrow (on average below 100
// words) or packing would not halve them, packed rows otherwise or when the window rows of all threads would take a
// quarter of the memory; HET_ROWS=packed|dense forces one.  The window code is v31's, at the same instruction count.
// (3) HET_PROF also prints the resident memory after every phase.  Decisions are the ones of v31 in both layouts.
//
// v31: (1) row x of B and KB stores only x's own word window [vlo[x], vhi[x]) (v29/v30: the span of the windows of
// x and of its neighbours, about twice as wide); every read of a row other than the edge's endpoints is clamped to
// that row's window, words outside it read as zero.  The overlay rows of the dynamic part are stored the same way
// (v30: GW words each, zero-filled per certificate), and the link sets F, Kc, tmpS are written and scanned only over
// the active word range (v30: cleared and scanned over all GW words per certificate).  Bitsets per vertex, 100000
// points: torus 138.8 -> 70.1 words, cube R^3 338.8 -> 172.4, cube R^4 623.6 -> 325.0; cube R^3 with 300000 points
// now trims (37.9 s, 4.3 GB on 2 threads; v30 ran out of memory).  (2) The number of threads is capped so that the
// T + 2 bitset copies stay within 60% of the physical memory (the decisions do not depend on it).  (3) full_check and
// oac_certify (unused since v15/v25) were removed.  HET_WINDOW_CHECK now poisons the words outside the own windows.
// Decisions are the ones of v30.
//
// v30: (1) point clouds: when the cells of side thr would outnumber 4n + 64 (clustered data, a long axis), only
// the occupied cells are kept (sorted keys, each cell's occupied neighbour cells listed once) instead of enlarging
// the cells, which multiplied the distances computed inside dense clusters (mixture, 300000 points: edges 25.6 s ->
// 2.4 s); same list, order and values.  (2) the walkers' copies of B are made before the sequential pass starts
// (one bitset copy less: torus 100000 788 MB, cube R^4 100000 2.76 -> 2.30 GB).  HET_PROF prints the row sizes.
// Decisions are the ones of v29.
//
// v29: (1) windowed rows: row x of B and KB stores only the words [wlo[x], whi[x]), the span of the word windows of
// x and of its neighbours after the locality relabelling (v28: all n/64 words of every row, n^2/4 bytes).  Every
// certificate reads rows of vertices adjacent to both endpoints of the edge, over word ranges inside the windows of
// both endpoints, hence inside the stored span.  HET_WINDOW_CHECK=1 (tests): full-width rows whose words outside
// the spans are all ones, so that a read outside a span would change the certificates; the decisions are the same
// in both layouts and the same as v28.  Torus, 60000 points: 2.4 GB -> 0.5 GB; 100000 and 300000 points now run.
// (2) het_greedy: greedy permutation (farthest point sampling) on a grid, with insertion radii, nearest landmark
// and covering radius, for the landmark filtrations of hetph (approximations with a proven bound).  (3) dense
// graphs above n = 8192 use the sorted value rows instead of the n x n value matrix.
//
// v28: (1) edge lists straight from point coordinates (het_points_count / het_points_fill, a grid on up to three
// coordinates; the same list, order and values as the condensed matrix of scipy's pdist, without that matrix) and
// the enclosing radius without the matrix; (2) the static check first tests the first nearest-neighbour candidate
// with one pass over the rows of a and b that neither stores nor counts the link (same result as v27); (3) setup
// arrays that are written before they are read are no longer zero-filled; (4) the condensed-matrix edge passes run
// on several threads.  Decisions are the ones of v27.
//
// v27: cheaper cone certificates.  The static check computes the coverage of the endpoints' nearest
// neighbours one at a time and stops at the first apex (v26 scored all four and collected more candidates
// first); a cone found at time s is confirmed in the sequential pass from the late joiners alone (the link
// is rebuilt only if the apex misses one), and the late joiners are not searched at all when neither
// endpoint has a kept edge.  The walkers (static part) no longer allocate the kept-edge state.  Every
// decision is the one of v26 (same apex, same candidates, same certificates).
//
// v26: lighter setup.  The value rows of a sparse graph are built by two counting passes (no sort per
// row), and the edge order by a radix sort with 11-bit digits on the significant bits (3 passes instead of
// 4 with 16-bit digits).  Same order, same decisions as v25.  HET_PROF=1 prints the phase times.
//
// v25: about 2x fewer instructions per certificate.  Apex candidates from the nearest neighbours
// of the endpoints (and of the vertex being attached, at every recursion level); the scan for
// the vertices closest to both endpoints only when those miss; coverages computed once; later
// changes of the link collected from kept-edge bitsets (not per-vertex lists) and cut at the cone
// horizon before sorting; connectivity of small sets by sweeps; the exact local fallback only
// on small sets (and on static links of high degree, where dismantling still pays).
//
// Deletes an edge e when, for every time t >= w(e), the link of e (clique complex on
// the common neighbourhood of its endpoints at time t) has vanishing reduced
// F2-homology in every degree q of the requested set Q:
//   cumulative bound p : Q = {-1, 0, ..., p-1}  -> preserves H_0 .. H_p
//   single degree p    : Q = {p-2, p-1}         -> preserves H_p only
// Edges are processed in decreasing order of value; every deletion is certified in
// the current (already trimmed) filtration, so deletions compose.
//
// Certificates, cheapest first:
//   (1) the link is a cone at all times >= w(e)            (= edge-collapse domination)
//   (2) only q in {-1,0} requested: link nonempty and connected at all times
//   (3) the link at time w(e) acyclic by ordered attachment onto a cone (Mayer-Vietoris), with dismantling and
//       exact Betti numbers on small sets, then every later change of the link checked in order (a joining
//       vertex: its neighbourhood in the link; an appearing edge: the common neighbourhood of its ends)
// Anything not certified is kept (always safe).
//
// C ABI:  het_trim(n, m, u, v, w, qmask, limits[4], keep_out, stats_out)
//   qmask bit (q+1) set  <=>  reduced homology in degree q must vanish (q=-1..4)
//   limits = {max_link, max_events, max_cycle_dim, max_triangles}  (0 = default)
//   stats = processed, trimmed, empty_link, cone, connected_p1, exact_pass, gave_up, failed, attach
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <climits>
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <functional>
#include <queue>
#include <tuple>
#include <string>
#include <type_traits>
#include <chrono>
#include <cstdio>
#include "het_compat.h"
#include <mutex>
#include <condition_variable>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

// 1: only certificates that hold over Z (cones, strong collapses, connectivity, attachments): the trimmed filtration
// then has the same integral homology, torsion included.  The one test it leaves out counts Betti numbers over F2, and
// links are asked for H_1 only when p >= 2: for p = 1 nothing changes.  Set for a whole process (hettda.torsion).
static std::atomic<int> het_integral{0};
extern "C" void het_set_integral(int on) { het_integral = on; }

using std::vector;
static double het_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// v44: f(t) for t = 0 .. T-1 on T threads (t = 0 on the caller)
template <class F> static void het_par(int T, F&& f) {
  if (T <= 1) { f(0); return; }
  vector<std::thread> th;
  th.reserve(T - 1);
  for (int t = 1; t < T; ++t) th.emplace_back([&f, t] { f(t); });
  f(0);
  for (auto& x : th) x.join();
}
// v32 (HET_PROF): resident memory of the process now and at its peak, MB (Linux; 0 elsewhere)
static void het_mem(double& now_mb, double& peak_mb) {
  now_mb = peak_mb = 0;
  if (FILE* f = std::fopen("/proc/self/status", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
      long kb = 0;
      if (std::sscanf(line, "VmRSS: %ld", &kb) == 1) now_mb = kb / 1024.0;
      if (std::sscanf(line, "VmHWM: %ld", &kb) == 1) peak_mb = kb / 1024.0;
    }
    std::fclose(f);
  }
}
static void het_mem_print(const char* where) {
  double a, b;
  het_mem(a, b);
  fprintf(stderr, "het memory %-22s now %8.0f MB, peak %8.0f MB\n", where, a, b);
}
typedef uint64_t word;
#ifdef __BMI2__
static const bool het_fast_pext = [] {
  __builtin_cpu_init();
  return !__builtin_cpu_is("amdfam17h");
}();
#endif
static const double INF = std::numeric_limits<double>::infinity();
// v48: a hint with this bit set is a geometric apex (het_geo_hints): see Ctx::static_check
static constexpr int HET_GEO = 1 << 30;
#ifdef __AVX2__
// v34: compaction of the nonzero 64-bit lanes of a 4-word vector (the words of a link): for each 4-bit lane mask, the
// permutevar8x32 indices that move the set lanes to the front, and the lane numbers in that order
struct HetLaneLut {
  alignas(32) int32_t p64[16][8];
  alignas(16) int32_t p32[16][4];
  HetLaneLut() {
    for (int m = 0; m < 16; ++m) {
      int o = 0;
      for (int j = 0; j < 4; ++j)
        if ((m >> j) & 1) { p64[m][2 * o] = 2 * j; p64[m][2 * o + 1] = 2 * j + 1; p32[m][o] = j; ++o; }
      for (; o < 4; ++o) { p64[m][2 * o] = 0; p64[m][2 * o + 1] = 1; p32[m][o] = 0; }
    }
  }
};
static const HetLaneLut het_lane_lut;
#endif
static inline int pc(word x) { return __builtin_popcountll(x); }
// v28: vectors whose elements are written before they are read are not zero-filled first (uvector): in a fresh
// process the zero fill was a pass over every setup array (torus 3000: 16 MB, 8% of the trimming instructions)
template <class T>
struct uninit_alloc : std::allocator<T> {
  template <class U> struct rebind { using other = uninit_alloc<U>; };
  uninit_alloc() = default;
  template <class U> uninit_alloc(const uninit_alloc<U>&) noexcept {}
  template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
  template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};
template <class T> using uvector = std::vector<T, uninit_alloc<T>>;

namespace {

static inline bool tb(const word* b, int i) { return (b[i >> 6] >> (i & 63)) & 1; }
static inline void mask_runs_count(word m, long long& cnt) { cnt += pc(m & ~(m << 1)); }  // runs of set bits

static long long* g_trace = nullptr;  // (debug: HET_OOO_TRACE) per position: thread, start, end, kind
static std::atomic<long long> g_seq{0};
static std::atomic<long long> g_geo_flag{0}, g_geo_hit{0};  // v48 (HET_PROF): geometric apexes given, used
static std::atomic<long long> g_cph[8];  // v48 (HET_PROF): the cells' subproblems by phase, ns over all threads
static unsigned long long* g_tenth = nullptr;  // (HET_PROF=2) claim times at each tenth of the order
static thread_local bool t_quiet = false;  // v39: a cell's subproblem (no HET_PROF report of its own)
static inline void het_pause() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

// v35: the adaptive give-up of the static attachment with out-of-order threads.  A single context gives up at an
// edge when, among the earlier edges in the order, more than 4000 attachments were tried and fewer than 1 in 30
// succeeded.  Every finished position records here whether it tried / succeeded (a ring of R positions; the prefix
// [0, pos) is summed in tries / oks); give_up(i) answers as the single context would at position i, waiting for the
// few earlier positions still in flight only when their outcomes could change the answer.
struct AdaptPrefix {
  static constexpr long long R = 1LL << 16;
  std::unique_ptr<std::atomic<uint8_t>[]> rec;  // per position mod R: 1 done, 2 tried, 4 succeeded
  alignas(64) std::atomic<long long> pos{0};
  std::atomic<long long> tries{0}, oks{0};  // over [0, pos) (changed under lock; read without it for bounds)
  alignas(64) std::atomic<long long> slow{0};  // (HET_PROF) verdicts that needed the scan
  long long min_tries = 4000, ratio = 30;  // (tests: HET_ADAPT=tries,ratio)
  alignas(64) std::atomic_flag lock = ATOMIC_FLAG_INIT;
  AdaptPrefix() : rec(new std::atomic<uint8_t>[R]) {
    for (long long i = 0; i < R; ++i) rec[i].store(0, std::memory_order_relaxed);
  }
  void lk() {
    int spins = 0;
    while (lock.test_and_set(std::memory_order_acquire)) {
      if (++spins > 64) std::this_thread::yield();
      else het_pause();
    }
  }
  void ul() { lock.clear(std::memory_order_release); }
  void advance_locked() {
    long long p = pos.load(std::memory_order_relaxed);
    while (true) {
      std::atomic<uint8_t>& r = rec[p & (R - 1)];
      const uint8_t v = r.load(std::memory_order_acquire);
      if (!(v & 1)) break;
      tries.store(tries.load(std::memory_order_relaxed) + ((v >> 1) & 1), std::memory_order_relaxed);
      oks.store(oks.load(std::memory_order_relaxed) + ((v >> 2) & 1), std::memory_order_relaxed);
      r.store(0, std::memory_order_relaxed);  // (free for position p + R)
      ++p;
    }
    pos.store(p, std::memory_order_release);
  }
  void complete(long long p, int tried, int ok) {
    rec[p & (R - 1)].store((uint8_t)(1 | (tried ? 2 : 0) | (ok ? 4 : 0)), std::memory_order_release);
  }
  void try_advance() {
    if (!lock.test_and_set(std::memory_order_acquire)) {
      advance_locked();
      ul();
    }
  }
  void help() {
    lk();
    advance_locked();
    ul();
  }
  bool give_up(long long i) {
    const long long mt = min_tries, ra = ratio;
    auto C = [mt, ra](long long T, long long K) { return T > mt && K * ra < T; };
    {
      // bounds without the lock (the counts only grow, and the prefix never passes the position in flight i):
      // T(i) <= tries + (i - pos), K(i) >= oks, and T(i) >= tries, K(i) <= oks + (i - pos)
      const long long P = pos.load(std::memory_order_acquire);
      const long long Tr = tries.load(std::memory_order_acquire), Kr = oks.load(std::memory_order_acquire);
      const long long u = i - P;
      if (!C(Tr + u, Kr)) return false;
      if (C(Tr, Kr + u)) return true;
    }
    slow.fetch_add(1, std::memory_order_relaxed);
    while (true) {
      lk();
      advance_locked();
      const long long p0 = pos.load(std::memory_order_relaxed);
      long long T0 = tries.load(std::memory_order_relaxed), K0 = oks.load(std::memory_order_relaxed), u = 0;
      const bool near = i - p0 <= 4096;
      if (near)
        for (long long p = p0; p < i; ++p) {
          const uint8_t v = rec[p & (R - 1)].load(std::memory_order_acquire);
          if (v & 1) { T0 += (v >> 1) & 1; K0 += (v >> 2) & 1; }
          else ++u;
        }
      ul();
      if (near) {
        // u earlier positions still in flight, each adding (0, 0), (1, 0) or (1, 1) to (tries, oks)
        if (!C(T0 + u, K0)) return false;
        if (C(T0, K0) && C(T0 + u, K0 + u)) return true;
      }
      std::this_thread::yield();
    }
  }
};

// v32: the fields that het_trim2 sets before it chooses the row layout; Ctx<packed> adds the rest
struct CtxPre {
  int n = 0, M = 0, GW = 0;
  const int *eu = nullptr, *ev = nullptr;
  const double* ew = nullptr;
  const double* Wt = nullptr;  // n*n edge values (shared, read-only), INF if absent
  vector<int> vlo, vhi;   // per vertex: word range of its neighbourhood
  int qmask = 0;
  int max_link = 160, max_events = 256, max_cycle = 6000, max_tri = 6000;
  bool adaptive = true;
  bool dense_wt = true;          // dense n*n matrix, or sorted CSR rows for sparse graphs
  const int* rp = nullptr;        // CSR row pointers (n+1)
  const int* rc = nullptr;        // CSR columns, increasing within a row
  const double* rv = nullptr;     // CSR values
  int exact_small_top = 96, exact_small_sub = 12;
  // v34: certificates in the link's local indices (local) or over v33's global word ranges.  HET_LOCAL=1|0 forces one;
  // by default the local indices go with the packed rows (wide windows: the links are spread thin over many words) and
  // v33's ranges with the window rows (narrow windows: dense links, where the global ranges cost no more than the
  // local rows and the dynamic part is cheaper)
  int local_cfg = -1;
  bool local = true;
  long long adapt_tries = 4000, adapt_ratio = 30;  // the adaptive give-up (tests: HET_ADAPT=tries,ratio)
  bool prefetch = true;  // v34: prefetch the rows of edges a few places ahead (HET_PREFETCH=0: off)
  bool fused_hint = true;  // v43: the fused test for an edge whose hint is in its link, any size (HET_FUSED_HINT=0: off)
  const uint8_t* fixed = nullptr;  // v39 (het_trim3): edges kept without a certificate (they stay in every link)
  // v42 (het_trim4): per input edge, a vertex near the middle of its ends (internal numbering) or -1: the first apex
  // candidate of its certificate (a cone of a dense link has its apex near the middle; the endpoints' nearest neighbours
  // lie near an end)
  const int* ehint = nullptr;
  long long geo_hit = 0;  // v48 (HET_PROF): static parts given by a geometric apex
};

// v32: one context type per row layout (packed rows or windows), so that each compiles without layout tests
template <bool PK>
struct Ctx : CtxPre {
  ~Ctx() { if (geo_hit) g_geo_hit.fetch_add(geo_hit, std::memory_order_relaxed); }  // (v48, HET_PROF)
  // ---------------------------------------------------------------- global
  vector<word> B;      // edges present at the current time s (value <= s, alive): run-compressed rows (below)
  vector<word> KB;     // kept edges with value > current s (present later); same layout
  // v32: compressed rows.  Row x stores only its words that hold neighbours of x in the input graph (gaps of at most
  // run_gap such words between them are stored too), in increasing order: its payload, starting at pb[x] in a payload
  // array (B, KB, a walker's B, an overlay copy).  The index is shared by all copies: the window of x is cut into the
  // 64-word chunks c0[x], c0[x] + 1, ... (entries coff[x] .. coff[x+1] - 1); entry e of chunk c has the mask cmask[e]
  // of the stored words of c and crank[e], the payload position of its first stored word.  Word k of row x is stored
  // iff bit k & 63 of its chunk's mask is set, at position crank[e] + popcount(cmask[e] below that bit); every other
  // word reads as zero.  A payload array starts with GW unused words.  v31 stored the whole window [vlo, vhi) of every
  // row (on average 70-355 words at 100000-300000 points, 83-95% of them zero); its reads, clamped to the window, now
  // walk the stored words (segs, segs2) or look one word up (word_pos).
  // When the windows are narrow the whole window is stored instead (packed = false, v31's rows: word k of row x at
  // position k - vlo[x]); there the dense scans are faster than the rank arithmetic (see het_trim2).
  static constexpr bool packed = PK;
  const int* c0 = nullptr;
  const long long* coff = nullptr;  // n + 1 entries
  const word* cmask = nullptr;
  const int* crank = nullptr;
  const long long* pb = nullptr;    // n + 1 entries: rows are consecutive in the payload
  const long long* rb0 = nullptr;   // windows: pb[x] - vlo[x], the index of word 0 of row x (v31's rbase)
  // HET_WINDOW_CHECK (tests): packed rows: an all-ones word before every chunk's stored words and after every row;
  // windows: full-width rows, all ones outside the window (v31)
  bool wcheck = false;
  vector<word> Kany;   // GW: vertices with at least one kept edge in KB
  // v35: the certificates read B, KB and Kany through these pointers: the context's own vectors (bind), or the ones of
  // another context (share: the out-of-order threads of het_trim2 all work on one copy)
  word *Bd = nullptr, *KBd = nullptr, *Kanyd = nullptr;
  // v45: KBnz has one bit per word of the KB array, set when the word gets its first kept edge (never cleared; windows
  // rows only): the events' list of kept edges in a link reads those words only (HET_KBNZ=0: v44's scan of the whole
  // range).  (Reading the late joiners through it too was slower: one more scattered read per word.)
  vector<word> KBnz;
  word* KBnzd = nullptr;
  bool use_nz = true;
  bool nz_late = true;  // v47: collect_late reads only KB's nonzero words through KBnz (HET_NZ_LATE=0: v45's scan)
  // the 64 bits of KBnz from bit p on (KBnz has two words beyond the last one in use)
  inline word nz_bits(long long p) const {
    const long long q = p >> 6;
    const int sh = (int)(p & 63);
    word v = KBnzd[q] >> sh;
    if (sh) v |= KBnzd[q + 1] << (64 - sh);
    return v;
  }
  // v47: prefetch the KBnz words of rows a and b over [lo, hi) (stage 1), then the KB and B words they mark (stage 2)
  inline void pf_nz1(int a, int b) const {
    if constexpr (!PK) {
      const int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi <= lo) return;
      for (int x : {a, b}) {
        __builtin_prefetch(KBnzd + ((rb0[x] + lo) >> 6));
        __builtin_prefetch(KBnzd + ((rb0[x] + hi - 1) >> 6));
      }
    } else {
      (void)a;
      (void)b;
    }
  }
  inline void pf_nz2(int a, int b) const {
    if constexpr (!PK) {
      const int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi - lo <= 32) {  // (collect_late scans such ranges whole)
        for (int x : {a, b})
          for (int k = lo; k < hi; k += 8) __builtin_prefetch(KBd + rb0[x] + k);
        return;
      }
      const long long pa = rb0[a] + lo, pq = rb0[b] + lo;
      const int len = hi - lo;
      for (int t = 0; t < len; t += 64) {
        word m = nz_bits(pa + t) | nz_bits(pq + t);
        if (len - t < 64) m &= (word(1) << (len - t)) - 1;
        while (m) {
          const int k = lo + t + __builtin_ctzll(m);
          m &= m - 1;
          __builtin_prefetch(KBd + rb0[a] + k);
          __builtin_prefetch(KBd + rb0[b] + k);
          __builtin_prefetch(Bd + rb0[a] + k);
          __builtin_prefetch(Bd + rb0[b] + k);
        }
      }
    } else {
      (void)a;
      (void)b;
    }
  }
  bool scan_kb_first = true;  // (tests: HET_SCAN2=0)
  bool v45_short = true, v45_ovl = true;  // (measurements: HET_V45SC=0, HET_OVL2=0)
  void bind() { Bd = B.data(); KBd = KB.data(); Kanyd = Kany.data(); KBnzd = KBnz.empty() ? nullptr : KBnz.data(); }
  void share(Ctx& o) { Bd = o.B.data(); KBd = o.KB.data(); Kanyd = o.Kany.data(); KBnzd = o.KBnzd; use_nz = o.use_nz; nz_late = o.nz_late; scan_kb_first = o.scan_kb_first; v45_short = o.v45_short; v45_ovl = o.v45_ovl; }
  inline void kb_set(long long o, word bit) {  // a kept edge's bit in KB (one thread)
    KBd[o] |= bit;
    if (KBnzd) KBnzd[o >> 6] |= word(1) << (o & 63);
  }
  inline void kb_set_atomic(long long o, word bit) {  // (out-of-order threads: KBnz before the release of the group)
    __atomic_fetch_or(&KBd[o], bit, __ATOMIC_RELEASE);
    if (KBnzd) {
      const word m = word(1) << (o & 63);
      if (!(__atomic_load_n(&KBnzd[o >> 6], __ATOMIC_RELAXED) & m)) __atomic_fetch_or(&KBnzd[o >> 6], m, __ATOMIC_RELEASE);
    }
  }
  // v35: the adaptive give-up of the static attachment (see give_up); null: this context's own counters
  struct AdaptPrefix* adapt_shared = nullptr;
  long long cur_pos = 0;  // position of the current edge in the order (for adapt_shared)
  vector<int> ecc_order;
  const int* deg0 = nullptr;  // degree of every vertex in the input graph (v28: bound for the fused test)
  int rlo = 0, rhi = 0;   // active word range of the current certificate
  vector<word> Cs, vis, fr, nx;
  int stamp = 0;
  long long st[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long att_try = 0, att_ok = 0, ex_try = 0, ex_ok = 0;
#ifdef HET_STATS
  // v31/v32 review (g++ -DHET_STATS, scale/link_stats.py): link sizes, the word range of the link, the words stored in
  // both rows (v32: the only ones read), and the cycles of computing the link (rdtsc)
  double z_s = 0;
  long long z_cnt = 0, z_cs = 0, z_words = 0, z_deg = 0, z_oac = 0, z_oacw = 0, z_oacm = 0, z_cyw = 0, z_ovl = 0;
#endif
  inline double wt(int x, int y) const {
    if (dense_wt) return Wt[(size_t)x * n + y];
    const int* p = rc + rp[x];
    int len = rp[x + 1] - rp[x];
    if (len == 0) return INF;
    while (len > 1) {  // (v34: lower bound without a data-dependent branch)
      const int half = len >> 1;
      p += (p[half - 1] < y) ? half : 0;
      len -= half;
    }
    return *p == y ? rv[p - rc] : INF;
  }
  // a row in some payload array: stored word k is d[b + word_pos(x, k)].  The base b of row x: packed, the row's
  // first stored word (pb[x]); windows, its word 0 (rb0[x], v31's rbase), so that word k is d[b + k].
  struct RowV { const word* d; long long b; };
  inline long long rowb(int x) const {
    if constexpr (!PK) return rb0[x];
    return pb[x];
  }
  inline RowV RB(int x) const { return RowV{Bd, rowb(x)}; }
  inline RowV RK(int x) const { return RowV{KBd, rowb(x)}; }
  // payload position of word k in row x (relative to the row's base), or -1 when the word is not stored
  inline long long word_pos(int x, int k) const {
    if (!packed) return (k >= vlo[x] && k < vhi[x]) ? k : -1;
    const long long e = coff[x] + ((k >> 6) - c0[x]);
    if (e < coff[x] || e >= coff[x + 1]) return -1;
    const word m = cmask[e];
    const int j = k & 63;
    if (!((m >> j) & 1)) return -1;
    return crank[e] + pc(m & ((word(1) << j) - 1));
  }
  // position of word k of row x when k is stored (the word of a neighbour of x in the input graph): no checks
  inline long long stored_pos(int x, int k) const {
    if constexpr (!PK) return k;
    const long long e = coff[x] + ((k >> 6) - c0[x]);
    return crank[e] + pc(cmask[e] & ((word(1) << (k & 63)) - 1));
  }
  inline long long word_idx(int x, int k) const { return rowb(x) + stored_pos(x, k); }
  // bit y of row x when y's word lies inside x's window
  inline bool bit_in_window(int x, RowV v, int y) const {
    const int k = y >> 6;
    if constexpr (!PK) return (v.d[v.b + k] >> (y & 63)) & 1;
    const long long e = coff[x] + ((k >> 6) - c0[x]);
    const word m = cmask[e];
    const int j = k & 63;
    return ((m >> j) & 1) && ((v.d[v.b + crank[e] + pc(m & ((word(1) << j) - 1))] >> (y & 63)) & 1);
  }
  // chunk mask of row x restricted to the words [lo, hi) (c: the chunk, e: its entry)
  static inline word range_mask(int c, int lo, int hi) {
    word m = ~word(0);
    if ((lo >> 6) == c) m &= ~word(0) << (lo & 63);
    if (((hi - 1) >> 6) == c && (hi & 63)) m &= ~(~word(0) << (hi & 63));
    return m;
  }
  // the runs of set bits of m in increasing order: g(j0, j1) for bits [j0, j1); stops when g returns true
  template <class G> static inline bool mask_runs(word m, G&& g) {
    while (m) {
      const int j = __builtin_ctzll(m);
      const word t = ~(m >> j);
      const int len = t ? __builtin_ctzll(t) : 64 - j;
      if (g(j, j + len)) return true;
      if (j + len >= 64) break;
      m &= ~word(0) << (j + len);
    }
    return false;
  }
  // f(k0, k1, w) for the stored words [k0, k1) of row x inside [lo, hi), in increasing order (w[k] is word k); stops
  // as soon as f returns true and returns whether it did
  template <class F> inline bool segs_any(int x, RowV v, int lo, int hi, F&& f) const {
    if (!packed) {  // the window
      const int k0 = std::max(lo, vlo[x]), k1 = std::min(hi, vhi[x]);
      return k0 < k1 && f(k0, k1, v.d + v.b);
    }
    if (lo >= hi) return false;
    const int cx = c0[x];
    const long long e0 = coff[x];
    const int c1 = std::min((hi - 1) >> 6, cx + (int)(coff[x + 1] - e0) - 1);
    for (int c = std::max(lo >> 6, cx); c <= c1; ++c) {
      const long long e = e0 + (c - cx);
      const word full = cmask[e];
      const int base = c * 64;
      if (mask_runs(full & range_mask(c, lo, hi), [&](int j0, int j1) {
            const long long p = crank[e] + pc(full & ((word(1) << j0) - 1));
            return f(base + j0, base + j1, v.d + (v.b + p - (base + j0)));
          }))
        return true;
    }
    return false;
  }
  template <class F> inline void segs(int x, RowV v, int lo, int hi, F&& f) const {
    segs_any(x, v, lo, hi, [&](int k0, int k1, const word* w) { f(k0, k1, w); return false; });
  }
  // f(k0, k1, ox, oy) for the words [k0, k1) inside [lo, hi) stored in both rows x and y, in increasing order, with
  // payload offsets: word k of x is at ox + k in a payload array whose row x starts at bx (y: oy, by)
  template <class F> inline bool segs2o_any(int x, long long bx, int y, long long by, int lo, int hi, F&& f) const {
    if (!packed) {  // the intersection of the windows
      const int k0 = std::max(lo, std::max(vlo[x], vlo[y])), k1 = std::min(hi, std::min(vhi[x], vhi[y]));
      return k0 < k1 && f(k0, k1, bx, by);
    }
    if (lo >= hi) return false;
    const int cx = c0[x], cy = c0[y];
    const long long ex = coff[x], ey = coff[y];
    const int c1 = std::min((hi - 1) >> 6, std::min(cx + (int)(coff[x + 1] - ex), cy + (int)(coff[y + 1] - ey)) - 1);
    for (int c = std::max(lo >> 6, std::max(cx, cy)); c <= c1; ++c) {
      const long long fx = ex + (c - cx), fy = ey + (c - cy);
      const word mx = cmask[fx], my = cmask[fy];
      const int base = c * 64;
      if (mask_runs(mx & my & range_mask(c, lo, hi), [&](int j0, int j1) {
            const word below = (word(1) << j0) - 1;
            const long long px = crank[fx] + pc(mx & below), py = crank[fy] + pc(my & below);
            return f(base + j0, base + j1, bx + px - (base + j0), by + py - (base + j0));
          }))
        return true;
    }
    return false;
  }
  // v34: g(k, ox, oy) for every word k stored in both rows x and y (packed rows; all of them lie in both windows), in
  // increasing order, with its payload positions relative to the rows' bases -- word by word over the bits of the
  // chunk masks (segs2o_any finds runs first: short runs cost more than they save)
  template <class G> inline void words2(int x, int y, G&& g) const {
    const int cx = c0[x], cy = c0[y];
    const long long ex = coff[x], ey = coff[y];
    const int c1 = std::min(cx + (int)(coff[x + 1] - ex), cy + (int)(coff[y + 1] - ey)) - 1;
    for (int c = std::max(cx, cy); c <= c1; ++c) {
      const long long fx = ex + (c - cx), fy = ey + (c - cy);
      const word mx = cmask[fx], my = cmask[fy];
      word m = mx & my;
      const long long rx = crank[fx], ry = crank[fy];
      while (m) {
        const int j = __builtin_ctzll(m);
        const word below = (word(1) << j) - 1;
        g(c * 64 + j, rx + pc(mx & below), ry + pc(my & below));
        m &= m - 1;
      }
    }
  }
  template <class F> inline bool segs2_any(int x, RowV vx, int y, RowV vy, int lo, int hi, F&& f) const {
    return segs2o_any(x, vx.b, y, vy.b, lo, hi, [&](int k0, int k1, long long ox, long long oy) {
      return f(k0, k1, vx.d + ox, vy.d + oy);
    });
  }
  template <class F> inline void segs2(int x, RowV vx, int y, RowV vy, int lo, int hi, F&& f) const {
    segs2_any(x, vx, y, vy, lo, hi, [&](int k0, int k1, const word* wx, const word* wy) { f(k0, k1, wx, wy); return false; });
  }
  // edge xy alive and present by time t (B: value <= s, KB: kept with value > s)
  inline bool present_by(int x, int y, double t) const {
    const long long p = word_pos(x, y >> 6);
    if (p < 0) return false;
    const long long i = rowb(x) + p;
    if ((Bd[i] >> (y & 63)) & 1) return true;
    return ((KBd[i] >> (y & 63)) & 1) && wt(x, y) <= t;
  }
  // dst = (row x in v) & msk over [lo, hi), zero outside its runs
  // (v32: the loops use their own counters and sums, not the caller's captured ones, so that they vectorize)
  inline void and_row(word* dst, int x, RowV v, const word* msk, int lo, int hi) const {
    if constexpr (!PK) {  // windows: v31's loops
      const word* r = v.d + v.b;
      const int p = std::min(hi, std::max(lo, vlo[x])), q = std::max(p, std::min(hi, vhi[x]));
      for (int k = lo; k < p; ++k) dst[k] = 0;
      for (int k = p; k < q; ++k) dst[k] = r[k] & msk[k];
      for (int k = q; k < hi; ++k) dst[k] = 0;
      return;
    }
    int prev = lo;
    segs(x, v, lo, hi, [&](int k0, int k1, const word* w) {
      for (int k = prev; k < k0; ++k) dst[k] = 0;
      for (int k = k0; k < k1; ++k) dst[k] = w[k] & msk[k];
      prev = k1;
    });
    for (int k = prev; k < hi; ++k) dst[k] = 0;
  }
  // members of Cs adjacent to y (the coverage of an apex candidate)
  inline int cover(int y) const {
    if constexpr (!PK) {  // windows: v31's loop
      const word* By = Bd + rb0[y];
      int cov = 0;
      for (int q = std::max(rlo, vlo[y]), qh = std::min(rhi, vhi[y]); q < qh; ++q) cov += pc(Cs[q] & By[q]);
      return cov;
    }
    int cov = 0;
    segs(y, RB(y), rlo, rhi, [&](int k0, int k1, const word* w) {
      int c = 0;
      for (int q = k0; q < k1; ++q) c += pc(Cs[q] & w[q]);
      cov += c;
    });
    return cov;
  }
  vector<word> core, Nx2;
  bool need(int q) const { return (qmask >> (q + 1)) & 1; }

  // ----------------------------------------------------------------- local
  int m = 0, W = 0;
  vector<int> cand;
  vector<word> adj, act, cur, scratch;
  vector<int> tmpi;
  vector<std::pair<int, double>> late;
  vector<uint8_t> late_kf;  // v45: per joiner, which of its edges to a and b are kept (1: a, 2: b)
  vector<std::pair<double, int>> jl;

  inline word* row(int i) { return &adj[(size_t)i * W]; }
  inline void setb(word* b, int i) { b[i >> 6] |= word(1) << (i & 63); }
  inline void clrb(word* b, int i) { b[i >> 6] &= ~(word(1) << (i & 63)); }
  int count(const word* b, int words) const {
    int c = 0;
    for (int k = 0; k < words; ++k) c += pc(b[k]);
    return c;
  }

  // ------------------------------------------------ local checks (small link)
  bool dismantle_core() {  // act <- core after removing dominated vertices; true if one vertex is left
    vector<word>& Nx = scratch;
    Nx.assign(W, 0);
    int alive_cnt = count(act.data(), W);
    bool changed = true;
    while (changed && alive_cnt > 1) {
      changed = false;
      for (int x = 0; x < m && alive_cnt > 1; ++x) {
        if (!tb(act.data(), x)) continue;
        const word* rx = row(x);
        for (int k = 0; k < W; ++k) Nx[k] = (rx[k] & act[k]);
        setb(Nx.data(), x);
        for (int y = 0; y < m; ++y) {
          if (y == x || !tb(Nx.data(), y)) continue;
          const word* ry = row(y);
          bool sub = true;
          for (int k = 0; k < W && sub; ++k) {
            word ny = (ry[k] & act[k]) | (((y >> 6) == k) ? (word(1) << (y & 63)) : 0);
            if (Nx[k] & ~ny) sub = false;
          }
          if (sub) {
            clrb(act.data(), x);
            --alive_cnt;
            changed = true;
            break;
          }
        }
      }
      budget -= (long long)m * m * W / 4;
    }
    return alive_cnt == 1;
  }

  bool connected_local() {
    int start = -1;
    for (int i = 0; i < m; ++i)
      if (tb(act.data(), i)) { start = i; break; }
    if (start < 0) return true;
    vector<word> v(W, 0), f(W, 0), x(W, 0);
    setb(v.data(), start);
    setb(f.data(), start);
    while (true) {
      std::fill(x.begin(), x.end(), 0);
      for (int i = 0; i < m; ++i)
        if (tb(f.data(), i)) {
          const word* r = row(i);
          for (int k = 0; k < W; ++k) x[k] |= r[k];
        }
      bool any = false;
      for (int k = 0; k < W; ++k) {
        x[k] &= act[k] & ~v[k];
        v[k] |= x[k];
        any |= (x[k] != 0);
      }
      if (!any) break;
      f.swap(x);
    }
    for (int k = 0; k < W; ++k)
      if (act[k] & ~v[k]) return false;
    return true;
  }

  struct Basis {
    int nw = 0;
    vector<int> pivot_row;
    vector<word> rows;
    int rank = 0;
    void init(int nbits) {
      nw = (nbits + 63) / 64;
      pivot_row.assign(std::max(nbits, 1), -1);
      rows.clear();
      rank = 0;
    }
    bool insert(vector<word>& v) {
      while (true) {
        int h = -1;
        for (int k = nw - 1; k >= 0; --k)
          if (v[k]) { h = k * 64 + 63 - __builtin_clzll(v[k]); break; }
        if (h < 0) return false;
        int r = pivot_row[h];
        if (r < 0) {
          pivot_row[h] = rank;
          rows.insert(rows.end(), v.begin(), v.end());
          ++rank;
          return true;
        }
        const word* br = &rows[(size_t)r * nw];
        for (int k = 0; k < nw; ++k) v[k] ^= br[k];
      }
    }
  };

  bool exact_betti(bool want2, int& b1, int& b2) {
    vector<int>& ntid = tmpi;
    ntid.assign((size_t)m * m, -1);
    vector<int> parent(m, -2), order;
    order.reserve(m);
    int comps = 0, n_act = 0, n_edges = 0;
    for (int i = 0; i < m; ++i) {
      if (!tb(act.data(), i)) continue;
      ++n_act;
      const word* r = row(i);
      for (int j = i + 1; j < m; ++j)
        if (tb(r, j)) ++n_edges;
    }
    vector<uint8_t> tree((size_t)m * m, 0);
    for (int s0 = 0; s0 < m; ++s0) {
      if (!tb(act.data(), s0) || parent[s0] != -2) continue;
      ++comps;
      parent[s0] = -1;
      size_t head = order.size();
      order.push_back(s0);
      while (head < order.size()) {
        int x = order[head++];
        const word* r = row(x);
        for (int y = 0; y < m; ++y)
          if (tb(r, y) && parent[y] == -2) {
            parent[y] = x;
            tree[(size_t)x * m + y] = tree[(size_t)y * m + x] = 1;
            order.push_back(y);
          }
      }
    }
    int n_nt = n_edges - (n_act - comps);
    if (n_nt > max_cycle) return false;
    int id = 0;
    for (int i = 0; i < m; ++i) {
      if (!tb(act.data(), i)) continue;
      const word* r = row(i);
      for (int j = i + 1; j < m; ++j)
        if (tb(r, j) && !tree[(size_t)i * m + j]) ntid[(size_t)i * m + j] = ntid[(size_t)j * m + i] = id++;
    }
    Basis Bs;
    Bs.init(n_nt);
    vector<word> vec(Bs.nw, 0);
    vector<std::array<int, 3>> tris;
    vector<word> common(W, 0);
    int n_tri = 0;
    bool full = (n_nt == 0);
    for (int i = 0; i < m; ++i) {
      if (!tb(act.data(), i)) continue;
      const word* ri = row(i);
      for (int j = i + 1; j < m; ++j) {
        if (!tb(ri, j)) continue;
        const word* rj = row(j);
        for (int k = 0; k < W; ++k) common[k] = ri[k] & rj[k];
        for (int k = j + 1; k < m; ++k) {
          if (!tb(common.data(), k)) continue;
          ++n_tri;
          if (want2) {
            if ((int)tris.size() >= max_tri) return false;
            tris.push_back({i, j, k});
          }
          if (!full) {
            std::fill(vec.begin(), vec.end(), 0);
            int a = ntid[(size_t)i * m + j], b = ntid[(size_t)j * m + k], c = ntid[(size_t)i * m + k];
            if (a >= 0) vec[a >> 6] ^= word(1) << (a & 63);
            if (b >= 0) vec[b >> 6] ^= word(1) << (b & 63);
            if (c >= 0) vec[c >> 6] ^= word(1) << (c & 63);
            Bs.insert(vec);
            if (Bs.rank == n_nt) full = true;
          }
        }
      }
      if (full && !want2) break;
    }
    int rank2 = (n_nt == 0) ? 0 : Bs.rank;
    b1 = n_nt - rank2;
    b2 = 0;
    if (!want2) return true;
    int need3 = n_tri - rank2;
    if (need3 == 0) return true;
    std::sort(tris.begin(), tris.end());
    auto tri_index = [&](int a, int b, int c) -> int {
      std::array<int, 3> key{a, b, c};
      return (int)(std::lower_bound(tris.begin(), tris.end(), key) - tris.begin());
    };
    Basis B3;
    B3.init(n_tri);
    vector<word> v3(B3.nw, 0);
    for (size_t t = 0; t < tris.size() && B3.rank < need3; ++t) {
      int i = tris[t][0], j = tris[t][1], k = tris[t][2];
      const word* ri = row(i);
      const word* rj = row(j);
      const word* rk = row(k);
      for (int l = k + 1; l < m; ++l) {
        if (!(tb(ri, l) && tb(rj, l) && tb(rk, l))) continue;
        std::fill(v3.begin(), v3.end(), 0);
        int f[4] = {tri_index(j, k, l), tri_index(i, k, l), tri_index(i, j, l), tri_index(i, j, k)};
        for (int q = 0; q < 4; ++q) v3[f[q] >> 6] ^= word(1) << (f[q] & 63);
        B3.insert(v3);
        if (B3.rank >= need3) break;
      }
    }
    b2 = need3 - B3.rank;
    return true;
  }

  // static link (Cs, adjacency B) connected?  Grow the component of w by whole neighbourhoods:
  // pick an unreached x, find a reached neighbour z of x, absorb N(z) n Cs.  2*GW words per step.
  vector<word> rest_, fail_;
  bool absorb_connected(int w) {
    core.resize(GW); rest_.resize(GW); fail_.resize(GW);
    bool any = false;
    {
      int prev = rlo;
      auto gap = [&](int k0, int k1) { for (int k = k0; k < k1; ++k) { core[k] = 0; rest_[k] = Cs[k]; fail_[k] = 0; } };
      segs(w, RB(w), rlo, rhi, [&](int k0, int k1, const word* bw) {
        gap(prev, k0);
        for (int k = k0; k < k1; ++k) { core[k] = Cs[k] & bw[k]; rest_[k] = Cs[k] & ~bw[k]; fail_[k] = 0; }
        prev = k1;
      });
      gap(prev, rhi);
    }
    core[w >> 6] |= word(1) << (w & 63);
    rest_[w >> 6] &= ~(word(1) << (w & 63));
    for (int k = rlo; k < rhi; ++k) any |= (rest_[k] != 0);
    if (!any) return true;
    bool absorbed_since_fail = false;
    int k0 = rlo, nfail = 0;
    while (true) {
      int x = -1;
      for (int k = k0; k < rhi; ++k) {
        word c = rest_[k] & ~fail_[k];
        if (c) { x = k * 64 + __builtin_ctzll(c); k0 = k; break; }
      }
      if (x < 0) {
        if (!nfail) return true;  // every unreached vertex was tried: none left
        if (!absorbed_since_fail) return false;  // nothing reachable any more
        nfail = 0;
        for (int k = rlo; k < rhi; ++k) fail_[k] = 0;
        absorbed_since_fail = false;
        k0 = rlo;
        continue;
      }
      int z = -1;
      segs_any(x, RB(x), rlo, rhi, [&](int k0, int k1, const word* bx) {
        for (int k = k0; k < k1; ++k) {
          const word t = bx[k] & core[k];
          if (t) { z = k * 64 + __builtin_ctzll(t); return true; }
        }
        return false;
      });
      if (z < 0) { fail_[x >> 6] |= word(1) << (x & 63); ++nfail; continue; }
      segs(z, RB(z), rlo, rhi, [&](int k0, int k1, const word* bz) {
        for (int k = k0; k < k1; ++k) {
          const word add = rest_[k] & bz[k];
          core[k] |= add;
          rest_[k] &= ~add;
        }
      });
      absorbed_since_fail = true;
    }
  }

  // p = 1, exact: the static link (connected) stays connected while late joiners enter.
  // Edges present at time t: B (value <= s) plus kept edges with s < value <= t (KB).
  vector<int> uf;
  int ufind(int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; }
  void uunite(int x, int y) { x = ufind(x); y = ufind(y); if (x != y) uf[x] = y; }
  bool late_connected_p1() {
    if (late.empty()) return true;
    late_fill();
    std::sort(late.begin(), late.end(),
              [](const std::pair<int, double>& x, const std::pair<int, double>& y) { return x.second < y.second; });
    const int L = (int)late.size();
    uf.resize(L + 1);
    for (int i = 0; i <= L; ++i) uf[i] = i;
    int i = 0;
    while (i < L) {
      int j = i;
      const double t = late[i].second;
      while (j < L && late[j].second == t) ++j;
      for (int k = i; k < j; ++k) {
        const int y = late[k].first;
        bool att = segs_any(y, RB(y), rlo, rhi, [&](int k0, int k1, const word* by) {
          for (int q = k0; q < k1; ++q)
            if (by[q] & Cs[q]) return true;
          return false;
        });
        if (!att)
          att = segs_any(y, RK(y), rlo, rhi, [&](int k0, int k1, const word* ky) {
            for (int q = k0; q < k1; ++q) {
              word x = ky[q] & Cs[q];
              while (x) {
                int bit = __builtin_ctzll(x);
                x &= x - 1;
                if (wt(y, q * 64 + bit) <= t) return true;
              }
            }
            return false;
          });
        if (att) uunite(k, L);
        for (int r = 0; r < j; ++r)
          if (r != k && present_by(y, late[r].first, t)) uunite(k, r);
      }
      const int root = ufind(L);
      for (int k = 0; k < j; ++k)
        if (ufind(k) != root) return false;
      i = j;
    }
    return true;
  }

  // ======================================================= ordered attachment (v7)
  // acyc(S, qs): sufficient test that the clique complex on the vertex set S (bitset, current
  // adjacency R) has vanishing reduced F2-homology in every degree q with bit (q+1) of qs set.
  // Start from a cone N[z] n S and attach the other vertices one at a time: attaching x whose
  // neighbourhood Nx in the current core satisfies (qs-1) keeps (qs) (Mayer-Vietoris:
  // H~q(K) -> H~q(K u x) -> H~(q-1)(Nx) is exact).  Small sets fall back to exact Betti numbers.
  vector<int> ovl_idx;            // global vertex -> overlay row, or -1 (use B)
  vector<word> ovl;               // overlay rows: B plus later kept edges activated so far
  vector<int> ovl_list;
  // an overlay row is a copy of the row's payload in B (v32: its stored words; v31: its window), at ovl_base[i] in ovl:
  // stored word k is ovl[ovl_base[i] + word_pos(x, k)].  ovl starts with GW unused words, like B.
  vector<long long> ovl_base;
  size_t ovl_top = 0;
  void reset_ovl() {
    for (int i : ovl_list) ovl_idx[i] = -1;
    ovl_list.clear();
    ovl_base.clear();
    ovl_top = (size_t)GW;
  }
  void need_ovl(int x) {
    if (ovl_idx[x] >= 0) return;
    // the row's region of the payload (with HET_WINDOW_CHECK: its poisoned words too), copied with the same layout
    long long start = pb[x], len = pb[x + 1] - pb[x];
    if (!packed) {
      if (wcheck) { start = pb[x] - vlo[x]; len = GW; }
      else if (!v45_ovl) len = vhi[x] - vlo[x];
      else {
        // v45: the words of the active range [flo, fhi) only (every read of an overlay row is a member's word there;
        // v31-v44 copied the whole window: 106 words a row on the 3x10^5 mixture)
        const int k0 = std::max(flo, vlo[x]), k1 = std::max(k0, std::min(fhi, vhi[x]));
        start = rb0[x] + k0;
        len = k1 - k0;
      }
    }
    if (ovl.size() < ovl_top + (size_t)len) ovl.resize(2 * (ovl_top + (size_t)len));
    ovl_idx[x] = (int)ovl_list.size();
    ovl_list.push_back(x);
    ovl_base.push_back((long long)ovl_top + (rowb(x) - start));
    if (len) std::memcpy(ovl.data() + ovl_top, Bd + start, sizeof(word) * len);
    ovl_top += (size_t)len;
  }
  inline void setov1(int x, int y) { ovl[ovl_base[ovl_idx[x]] + stored_pos(x, y >> 6)] |= word(1) << (y & 63); }
  vector<int> central;            // apex candidates for this certificate
  vector<int> tmpc;               // coverage of each candidate in tmpi when known, else -1
  int pre_bz = -1, pre_bc = -1;   // static check: best candidate and its coverage, for acyc depth 0
  const int* knn = nullptr;       // n*KNN nearest neighbours (smallest edge values), -1 padded
  int KNN = 0;
  int hint[40];                   // per depth: the vertex whose neighbourhood the set S is, or -1
  vector<vector<word>> dbuf;      // scratch per recursion depth
  long long budget = 0;
  int flo = 0, fhi = 0;           // active word range
  // exact local fallback (dismantling, exact Betti numbers) after a failed attachment: only for small
  // sets by default -- on large links it almost never succeeds (the link really has homology)
  // exact local fallback after a failed attachment (dismantling; exact Betti numbers up to degree 2).
  // On large links it almost never succeeds (the link really has homology), so by default it runs on
  // small sets only -- except for the static link of a high degree (Q beyond degree 2), where only
  // dismantling applies and it does certify links the attachment misses.
  int exact_limit(int qs, int depth) const {
    return (depth == 0 && (qs & ~15)) ? exact_small_top : exact_small_sub;
  }
  int acc_div = 16, cmax = 4, npicks = 3;  // apex search: stop once a candidate misses at most cnt/acc_div
  int pick_max = 256;  // links up to this size: apex candidates = vertices closest to both endpoints
  int sweep_max = 4, sweep_cnt = 64;  // connectivity by sweeps for small sets or few missing vertices
  long long oac_try = 0, oac_ok = 0;
  // v36: the last static check: 0 = did not reach the attachment, 1 = tried it, 2 = gave it up (adaptive).  A walker
  // records it with its static result; the sequential pass then applies the single context's give-up verdict.
  int att_state = 0;
  // the static attachment is given up (S_UNKNOWN: the edge is kept) once more than 4000 have been tried and fewer than
  // 1 in 30 succeeded.  v35: with several out-of-order threads the counts are those of all earlier edges in the order,
  // as a single context counts them (AdaptPrefix), so that the decisions do not depend on the number of threads
  inline bool give_up();
  inline RowV R(int x) const {
    const int i = ovl_idx[x];
    return i < 0 ? RB(x) : RowV{ovl.data(), ovl_base[i]};
  }
  inline word* buf(int depth, int k) { return &dbuf[depth * 4 + k][0]; }
  int cnt_range(const word* S) const {
    int c = 0;
    for (int k = flo; k < fhi; ++k) c += pc(S[k]);
    return c;
  }

  bool exact_local(const word* S, int qs) {
    cand.clear();
    for (int k = flo; k < fhi; ++k) {
      word x = S[k];
      while (x) { int bit = __builtin_ctzll(x); x &= x - 1; cand.push_back(k * 64 + bit); }
    }
    m = (int)cand.size();
    if (m == 0) return !(qs & 1);
    W = (m + 63) / 64;
    adj.assign((size_t)m * W, 0);
    act.assign(W, 0);
    for (int i = 0; i < m; ++i) {
      setb(act.data(), i);
      const int x = cand[i];
      word* ri = row(i);
      // the members inside x's runs (cand is increasing)
      int j = 0;
      segs(x, R(x), cand[0] >> 6, (cand[m - 1] >> 6) + 1, [&](int k0, int k1, const word* w) {
        while (j < m && (cand[j] >> 6) < k0) ++j;
        for (; j < m && (cand[j] >> 6) < k1; ++j)
          if (j != i && ((w[cand[j] >> 6] >> (cand[j] & 63)) & 1)) setb(ri, j);
      });
    }
    budget -= (long long)m * m / 8;
    // strong collapse: removing a dominated vertex (N[x] in N[y]) preserves the homotopy type
    if (dismantle_core()) return true;  // the core is a point: acyclic in every degree
    for (int i = 0; i < m; ++i) {
      word* ri = row(i);
      for (int k = 0; k < W; ++k) ri[k] &= act[k];
    }
    if ((qs & 2) && !connected_local()) return false;
    if (qs & ~15) return false;  // exact Betti numbers only up to degree 2
    if ((qs & 12) && het_integral) return false;  // Betti numbers over F2 do not exclude odd torsion
    if (qs & 12) {
      int b1 = 0, b2 = 0;
      if (!exact_betti((qs & 8) != 0, b1, b2)) return false;  // too big: unknown -> no
      if ((qs & 4) && b1) return false;
      if ((qs & 8) && b2) return false;
    }
    return true;
  }

  bool connected_from(const word* S, int z0, int cnt, int depth) {
    word* reach = buf(depth, 0);
    word* rest = buf(depth, 3);
    const int zw = z0 >> 6;
    const word zb = word(1) << (z0 & 63);
    int restc = 0;
    {
      int prev = flo;
      auto gap = [&](int k0, int k1) {  // words outside z0's stored words: nothing of them reached yet
        int c = 0;
        for (int k = k0; k < k1; ++k) {
          const word t = S[k] & ~(k == zw ? zb : word(0));
          reach[k] = 0;
          rest[k] = t;
          c += pc(t);
        }
        restc += c;
      };
      segs(z0, R(z0), flo, fhi, [&](int k0, int k1, const word* rz) {
        gap(prev, k0);
        int c = 0;
        for (int k = k0; k < k1; ++k) {
          const word s = S[k], r = rz[k];
          reach[k] = s & r;
          const word t = s & ~r & ~(k == zw ? zb : word(0));
          rest[k] = t;
          c += pc(t);
        }
        restc += c;
        prev = k1;
      });
      gap(prev, fhi);
    }
    reach[zw] |= zb;
    budget -= 2 * (fhi - flo);
    if (!restc) return true;
    if (restc <= sweep_max || cnt <= sweep_cnt) {
      // few vertices left: sweeps (a vertex with a neighbour in reach joins reach; reach grows during
      // a sweep); a sweep without change leaves the rest disconnected from reach
      while (budget >= 0) {
        bool changed = false;
        for (int k = flo; k < fhi; ++k) {
          word x = rest[k];
          while (x) {
            const int bit = __builtin_ctzll(x);
            x &= x - 1;
            const int xv = k * 64 + bit;
            int q = fhi;  // the first word with a neighbour in reach (fhi: none; the budget of a whole scan)
            segs_any(xv, R(xv), flo, fhi, [&](int k0, int k1, const word* rx) {
              for (int t = k0; t < k1; ++t)
                if (rx[t] & reach[t]) { q = t; return true; }
              return false;
            });
            budget -= (q - flo + 1);
            if (q < fhi) {
              reach[k] |= word(1) << bit;
              rest[k] &= ~(word(1) << bit);
              changed = true;
              if (--restc == 0) return true;
            }
          }
        }
        if (!changed) return false;
      }
      return false;
    }
    // grow by whole neighbourhoods: pick an unreached x, find a reached neighbour z of x, absorb N(z);
    // failed vertices are parked in fail (words outside [flo,fhi) unused)
    if (fail_.size() < (size_t)GW) fail_.assign(GW, 0);
    word* fail = fail_.data();
    for (int k = flo; k < fhi; ++k) fail[k] = 0;
    bool absorbed_since_fail = false;
    int k0 = flo;
    while (budget >= 0) {
      int x = -1;
      for (int k = k0; k < fhi; ++k) {
        word c = rest[k] & ~fail[k];
        if (c) { x = k * 64 + __builtin_ctzll(c); k0 = k; break; }
      }
      if (x < 0) {
        if (!restc) return true;
        if (!absorbed_since_fail) return false;
        for (int k = flo; k < fhi; ++k) fail[k] = 0;
        absorbed_since_fail = false;
        k0 = flo;
        continue;
      }
      int z = -1;
      segs_any(x, R(x), flo, fhi, [&](int k0, int k1, const word* rx) {
        for (int k = k0; k < k1; ++k) {
          const word t = rx[k] & reach[k];
          if (t) { z = k * 64 + __builtin_ctzll(t); return true; }
        }
        return false;
      });
      budget -= (fhi - flo);
      if (z < 0) { fail[x >> 6] |= word(1) << (x & 63); continue; }
      int got = 0;
      segs(z, R(z), flo, fhi, [&](int k0, int k1, const word* rzz) {
        int g = 0;
        for (int k = k0; k < k1; ++k) {
          const word add = rest[k] & rzz[k];
          reach[k] |= add;
          rest[k] &= ~add;
          g += pc(add);
        }
        got += g;
      });
      restc -= got;
      if (!restc) return true;
      budget -= (fhi - flo);
      absorbed_since_fail = true;
    }
    return false;
  }

  bool acyc(const word* S, int qs, int depth) {
    const int cnt = cnt_range(S);
    budget -= (fhi - flo);
    return acyc_c(S, cnt, qs, depth);
  }
  bool acyc_c(const word* S, int cnt, int qs, int depth) {
    if (cnt == 0) return !(qs & 1);
    qs &= ~1;
    if (!qs || cnt == 1) return true;
    if (qs == 2) {  // connectivity only: absorb from a central member (its first step is the cone test)
      int z = -1;
      if (hint[depth] >= 0) {  // S = neighbourhood of hint: its nearest neighbours cover most of S
        const int* kn = knn + (size_t)hint[depth] * KNN;
        for (int i = 0; i < KNN && kn[i] >= 0; ++i) {
          const int c = kn[i], zw = c >> 6;
          if (zw >= flo && zw < fhi && tb(S, c)) { z = c; break; }
        }
      }
      if (z < 0)
      for (int c : central) {
        const int zw = c >> 6;
        if (zw >= flo && zw < fhi && tb(S, c)) { z = c; break; }
      }
      if (z < 0)
        for (int k = flo; k < fhi; ++k)
          if (S[k]) { z = k * 64 + __builtin_ctzll(S[k]); break; }
      bool ok = connected_from(S, z, cnt, depth);
      if (!ok && budget >= 0 && cnt <= exact_limit(qs, depth)) ok = exact_local(S, qs);
      return ok;
    }
    // apex candidates: certificate-wide central vertices, then a few members of S
    int bestz = -1, bestcov = -1, tried = 0;
    const int hx = hint[depth];
    const int good = acc_div > 0 ? cnt - 1 - std::max(1, cnt / acc_div) : cnt;  // early accept
    auto consider = [&](int z) {
      int cov = 0;
      segs(z, R(z), flo, fhi, [&](int k0, int k1, const word* rz) {
        int c = 0;
        for (int k = k0; k < k1; ++k) c += pc(S[k] & rz[k]);
        cov += c;
      });
      budget -= (fhi - flo);
      ++tried;
      if (cov > bestcov) { bestcov = cov; bestz = z; }
    };
    if (hx >= 0) {
      const int* kn = knn + (size_t)hx * KNN;
      for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
        const int z = kn[i], zw = z >> 6;
        if (zw >= flo && zw < fhi && tb(S, z)) { ++got; consider(z); if (bestcov == cnt - 1) return true; }
      }
    }
    if (depth == 0 && pre_bz >= 0) {  // static link: candidates already scored by static_apex
      bestz = pre_bz;
      bestcov = pre_bc;
      pre_bz = -1;
    } else if (bestcov < good)
    for (int z : central) {
      const int zw = z >> 6;
      if (zw >= flo && zw < fhi && tb(S, z)) { consider(z); if (bestcov == cnt - 1) return true; if (bestcov >= good) break; }
      if (tried >= cmax + (hx >= 0 ? 2 : 0)) break;
    }
    if (bestcov < good) {
      // a few members spread over the word range: first bit of the first, middle and last word
      int lo_w = flo, hi_w = fhi - 1;
      while (lo_w <= hi_w && !S[lo_w]) ++lo_w;
      while (hi_w >= lo_w && !S[hi_w]) --hi_w;
      if (lo_w <= hi_w) {
        int mid = (lo_w + hi_w) / 2;
        while (mid <= hi_w && !S[mid]) ++mid;
        int picks[3] = {lo_w * 64 + __builtin_ctzll(S[lo_w]), mid * 64 + __builtin_ctzll(S[mid]),
                        hi_w * 64 + 63 - __builtin_clzll(S[hi_w])};
        for (int t = 0; t < npicks; ++t) {
          if (t && picks[t] == picks[t - 1]) continue;
          consider(picks[t]);
          if (bestcov == cnt - 1) return true;
          if (bestcov >= good) break;
        }
      }
    }
    if (bestcov == cnt - 1) return true;  // cone
    if (budget < 0) return false;
    bool ok;
    if (qs == 2) ok = connected_from(S, bestz, cnt, depth);
    else if (depth >= 7) ok = false;
    else {
      // attachment onto the cone N[bestz] n S
      word* core = buf(depth, 1);
      word* N = buf(depth, 2);
      and_row(core, bestz, R(bestz), S, flo, fhi);
      core[bestz >> 6] |= word(1) << (bestz & 63);
      int cc = bestcov + 1;
      const int sq = qs >> 1;
      ok = false;
      for (int pass = 0; pass < 3 && budget >= 0; ++pass) {
        bool progress = false;
        for (int k = flo; k < fhi && budget >= 0; ++k) {
          word rest = S[k] & ~core[k];
          while (rest && budget >= 0) {
            int bit = __builtin_ctzll(rest);
            rest &= rest - 1;
            const int x = k * 64 + bit;
            int nc = 0, prev = flo;
            segs(x, R(x), flo, fhi, [&](int k0, int k1, const word* rx) {
              for (int t = prev; t < k0; ++t) N[t] = 0;
              int c = 0;
              for (int t = k0; t < k1; ++t) { const word u = rx[t] & core[t]; N[t] = u; c += pc(u); }
              nc += c;
              prev = k1;
            });
            for (int t = prev; t < fhi; ++t) N[t] = 0;
            budget -= 2 * (fhi - flo);
            hint[depth + 1] = k * 64 + bit;
            if (acyc_c(N, nc, sq, depth + 1)) { core[k] |= word(1) << bit; ++cc; progress = true; }
          }
        }
        if (cc == cnt) { ok = true; break; }
        if (!progress) break;
      }
    }
    if (!ok && budget >= 0 && cnt <= exact_limit(qs, depth)) ok = exact_local(S, qs);
    return ok;
  }

  // static link at time s acyclic (attachment / exact), then exact propagation through every
  // later change of the link: a vertex y joining with neighbourhood Ny needs Ny acyclic in
  // (Q-1), an edge cd appearing needs the common neighbourhood C acyclic in (Q-2).
  struct Ev { double t; int x, y; };  // y < 0: vertex x joins; else edge xy appears
  vector<Ev> evs;
  vector<double> tjoin;
  vector<int> tstamp;
  int tst = 0;
  vector<word> Fm, Kc, tmpS;
  bool cumulative() const {  // Q = {-1, ..., p-1}
    int x = qmask + 1;
    return (x & (x - 1)) == 0;
  }
  // ---------------------------------------------------------------- per edge (v15)
  // The certificate of e splits into a static part (the link at time s = w(e)) and a dynamic
  // part (every later change of the link).  When e is processed all edges of value < s are
  // still present, so the static part depends only on the original graph and can be computed
  // for all edges in parallel; the dynamic part depends on which larger edges were kept.
  enum { S_EMPTY = 0, S_CONE = 1, S_OK = 2, S_FAIL = 3, S_UNKNOWN = 4 };
  int cs_last = 0;

  // (v27: only the words of the previous range that the new one does not overwrite are cleared, inline: the
  // compiler made the clearing loop a memset call, ~110 instructions per edge)
  __attribute__((optimize("no-tree-loop-distribute-patterns")))
  void set_range_and_Cs(int a, int b) {
    int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
    if (hi < lo) hi = lo;
    for (int k = rlo; k < rhi && k < lo; ++k) Cs[k] = 0;
    for (int k = std::max(rlo, hi); k < rhi; ++k) Cs[k] = 0;
    rlo = lo;
    rhi = hi;
#ifdef HET_STATS
    const unsigned long long t0 = __rdtsc();
#endif
    int cs = 0;
    if constexpr (!PK) {  // windows: [rlo, rhi) lies in both
      const word* Ba = Bd + rb0[a];
      const word* Bb = Bd + rb0[b];
      for (int k = rlo; k < rhi; ++k) { Cs[k] = Ba[k] & Bb[k]; cs += pc(Cs[k]); }
    } else {  // v32: the words stored in both rows; zero between them
      int prev = rlo;
      segs2(a, RB(a), b, RB(b), rlo, rhi, [&](int k0, int k1, const word* Ba, const word* Bb) {
        for (int k = prev; k < k0; ++k) Cs[k] = 0;
        int c = 0;
        for (int k = k0; k < k1; ++k) { Cs[k] = Ba[k] & Bb[k]; c += pc(Cs[k]); }
        cs += c;
        prev = k1;
      });
      for (int k = prev; k < rhi; ++k) Cs[k] = 0;
    }
    cs_last = cs;
#ifdef HET_STATS
    const unsigned long long t1 = __rdtsc();
    ++z_cnt; z_cs += cs; z_words += rhi - rlo; z_deg += deg0[a] + deg0[b];
    z_cyw += (long long)(t1 - t0);
    segs2(a, RB(a), b, RB(b), rlo, rhi, [&](int k0, int k1, const word*, const word*) { z_ovl += k1 - k0; });
#endif
  }

  // members of the link among the KNN nearest neighbours of a and b (two each) -> tmpi; with their
  // coverage of the link in tmpc when score is set (else -1).  Returns the best coverage (-1 if none).
  int endpoint_neighbours(int a, int b, bool score) {
    int bc = -1;
    for (int side = 0; side < 2; ++side) {
      const int* kn = knn + (size_t)(side ? b : a) * KNN;
      for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
        const int y = kn[i];
        if (!tb(Cs.data(), y)) continue;
        int cov = -1;
        if (score) {
          cov = cover(y);
          bc = std::max(bc, cov);
        }
        tmpi.push_back(y);
        tmpc.push_back(cov);
        ++got;
      }
    }
    return bc;
  }

  void pick_candidates(int a, int b, int cs) {  // apex candidates for the static link -> tmpi
    tmpi.clear();
    tmpc.clear();  // coverage of a candidate when already known, else -1
    if (cs <= pick_max) {
      // the nearest neighbours of the endpoints first (cheap; good apexes on low-dimensional data);
      // the scan for the 4 vertices closest to both endpoints only when none of them covers nearly
      // all of the link.  v42: the edge's hint before them (the list static_check builds)
      int bc = -1;
      if (cur_hint >= 0 && tb(Cs.data(), cur_hint)) {
        bc = cover(cur_hint);
        tmpi.push_back(cur_hint);
        tmpc.push_back(bc);
      }
      bc = std::max(bc, endpoint_neighbours(a, b, true));
      pick_rest(a, b, cs, bc);
    } else {  // big link: globally central vertices and the nearest neighbours of the endpoints
      if (cur_hint >= 0 && tb(Cs.data(), cur_hint)) { tmpi.push_back(cur_hint); tmpc.push_back(-1); }  // v42: the hint first
      int found = 0, scanned = 0;
      for (int x : ecc_order) {
        if (++scanned > 128 || found >= 3) break;
        if (tb(Cs.data(), x)) { tmpi.push_back(x); tmpc.push_back(-1); ++found; }
      }
      endpoint_neighbours(a, b, false);
      first_members();
    }
  }
  // the first two members of Cs as candidates
  void first_members() {
    for (int k = rlo, got = 0; k < rhi && got < 2; ++k)
      if (Cs[k]) { tmpi.push_back(k * 64 + __builtin_ctzll(Cs[k])); tmpc.push_back(-1); ++got; }
  }
  // small link, after the endpoints' nearest neighbours (best coverage bc): the scan for the 4 vertices
  // closest to both endpoints when none of them covers nearly all of the link, then the first members
  void pick_rest(int a, int b, int cs, int bc) {
    {
      if (bc < cs - 1 - std::max(2, cs / 16)) {  // one pass, 4-slot insertion
        double bj[4] = {INF, INF, INF, INF};
        int by[4] = {-1, -1, -1, -1};
        const double* Wa = dense_wt ? &Wt[(size_t)a * n] : nullptr;
        const double* Wb = dense_wt ? &Wt[(size_t)b * n] : nullptr;
        int pa = dense_wt ? 0 : rp[a], pb = dense_wt ? 0 : rp[b];
        for (int k = rlo; k < rhi; ++k) {
          word x = Cs[k];
          while (x) {
            int bit = __builtin_ctzll(x);
            x &= x - 1;
            int y = k * 64 + bit;
            double j;
            if (dense_wt) j = std::max(Wa[y], Wb[y]);
            else {  // Cs is inside N(a) n N(b): both rows contain y
              while (rc[pa] < y) ++pa;
              while (rc[pb] < y) ++pb;
              j = std::max(rv[pa], rv[pb]);
            }
            if (j < bj[3]) {
              int p = 3;
              while (p > 0 && bj[p - 1] > j) { bj[p] = bj[p - 1]; by[p] = by[p - 1]; --p; }
              bj[p] = j; by[p] = y;
            }
          }
        }
        for (int i = 0; i < 4; ++i) if (by[i] >= 0) { tmpi.push_back(by[i]); tmpc.push_back(-1); }
      }
    }
    first_members();
  }

  int static_apex(int& best_w, int& best_cov, int cs) {  // a candidate adjacent to all of Cs, or -1
    best_w = -1;
    best_cov = -1;
    for (size_t ci = 0; ci < tmpi.size(); ++ci) {
      int w = tmpi[ci];
      bool dup = false;
      for (size_t cj = 0; cj < ci; ++cj) dup |= (tmpi[cj] == w);
      if (dup) continue;
      int cov = tmpc[ci];
      if (cov < 0) cov = cover(w);
      if (cov > best_cov) { best_cov = cov; best_w = w; }
      if (cov == cs - 1) return w;  // every candidate is a member of Cs (no self loops in B)
    }
    return -1;
  }

  // static part: is the link at time s acyclic in the degrees of Q?  (uses only B)
  // v28: the fused test.  The first candidate of the list (the first nearest neighbour of a, else of b, that is in
  // the link) is found from the rows of a and b, and one pass over them checks that every other member of the
  // link is its neighbour, stopping at the first word with a member that is not.  The link is not stored and not
  // counted: a cone at y0 has at most deg0(y0) + 1 members, so when that is <= pick_max the link is small and
  // y0 is the first apex of the v27 list, the same result.  certify_dyn stores the link only if it needs it
  // (cs_stored = false).  On a miss everything continues as in v27.  The test is dropped for the rest of the run
  // when fewer than 60% of the first 1024 tries find the apex (high-dimensional links: there the misses, which
  // repeat the search of the first candidate, cost more than the hits save).
  // v43: an edge whose hint is in its link tests the hint first in both lists (v42: the small links' list and the big
  // links' pick_candidates), so an apex hint is the answer whatever the size of the link: the fused test takes it with
  // no limit on its degree, under a switch of its own (fused_h_on: off when fewer than 60% of its first 1024 tries
  // find the apex; fh_try / fh_hit); the first nearest neighbour keeps v28's rule (fused_on, deg0 < pick_max)
  // (fast_cone: the static part found its apex before the whole list; v26-v43's dynamic part then built the list)
  bool fast_cone = false, cs_stored = true, fused_on = true, fused_h_on = true;
  int cur_hint = -1;  // v42: the hint of the edge being certified (static_check, static_check_l)
  long long hz_try = 0, hz_hit = 0, nz_try = 0, nz_hit = 0;  // (HET_PROF: hints tried / apexes; first NN tried / apexes)


  long long fz_try = 0, fz_hit = 0, fh_try = 0, fh_hit = 0;
  // the fused test of static_check (v28; v34: a function of its own; static_check_l tests the same candidate on the
  // link's words): S_CONE or -1
  int fused_test(int a, int b, int& apex, int& cand2) {
    const RowV va = RB(a), vb = RB(b);
    // the rows of a and b are read inside the intersection of their windows (the words of the link)
    int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
    if (hi < lo) hi = lo;
    int y0 = -1;
    if (cur_hint >= 0) {  // v42: the edge's hint heads the list when it is in the link
      const int h = cur_hint, hw = h >> 6;
      if constexpr (!PK) {
        if (hw >= lo && hw < hi && tb(Bd + rb0[a], h) && tb(Bd + rb0[b], h)) y0 = h;
      } else {
        if (hw >= lo && hw < hi && bit_in_window(a, va, h) && bit_in_window(b, vb, h)) y0 = h;
      }
    }
    // (v43: y0 is then the hint, the first candidate of either list; HET_FUSED_HINT=0: v42's rule for it)
    const bool by_hint = y0 >= 0 && fused_hint;
    if (by_hint ? !fused_h_on : !fused_on) return -1;
    for (int side = 0; side < 2 && y0 < 0; ++side) {
      const int* kn = knn + (size_t)(side ? b : a) * KNN;
      if constexpr (!PK) {  // windows: the rows of a and b as v31 read them
        const word* Ba = Bd + rb0[a];
        const word* Bb = Bd + rb0[b];
        for (int i = 0; i < KNN && kn[i] >= 0; ++i) {
          const int yw = kn[i] >> 6;
          if (yw >= lo && yw < hi && tb(Ba, kn[i]) && tb(Bb, kn[i])) { y0 = kn[i]; break; }
        }
      } else {
        for (int i = 0; i < KNN && kn[i] >= 0; ++i) {
          const int yw = kn[i] >> 6;
          if (yw >= lo && yw < hi && bit_in_window(a, va, kn[i]) && bit_in_window(b, vb, kn[i])) { y0 = kn[i]; break; }
        }
      }
    }
    if (y0 >= 0 && (by_hint || deg0[y0] < pick_max)) {
      // y0 itself is a member of the link but not its own neighbour: its bit is masked out of word ky0 of the link
      // (v35: masked in the loops; v28-v34 cleared it in this context's copy of B for the pass, which a shared B
      // does not allow)
      const int ky0 = y0 >> 6;
      const word keep0 = ~(word(1) << (y0 & 63));
      auto m0 = [&](int k) -> word { return k == ky0 ? keep0 : ~word(0); };
      // every member of the link (in a word stored in both rows) must be a neighbour of y0: a member in a word
      // that y0's row does not store is not
      bool cone = true;
      if constexpr (!PK) {  // windows (v31): one pass over [lo, hi), split at y0's window
        const word* Ba = Bd + rb0[a];
        const word* Bb = Bd + rb0[b];
        const word* By = Bd + rb0[y0];
        const int yl = std::min(hi, std::max(lo, vlo[y0])), yh = std::max(yl, std::min(hi, vhi[y0]));
        // v43: an OR over chunks of 32 words (vectorised, as the link's making), y0's own word alone: wide links (the
        // hints' dense rows) went word by word at 2 words a branch, slower than making the link and covering it
        {
          word x = Ba[ky0] & Bb[ky0] & keep0;
          if (ky0 >= yl && ky0 < yh) x &= ~By[ky0];
          cone = !x;
        }
        auto run2 = [&](int k0, int k1) -> bool {  // no member of the link in [k0, k1) (outside y0's window)
          for (int c0 = k0; c0 < k1; c0 += 32) {
            const int c1 = std::min(k1, c0 + 32);
            word acc = 0;
            for (int k = c0; k < c1; ++k) acc |= Ba[k] & Bb[k];
            if (acc) return false;
          }
          return true;
        };
        auto run3 = [&](int k0, int k1) -> bool {  // every member of the link in [k0, k1) is a neighbour of y0
          for (int c0 = k0; c0 < k1; c0 += 32) {
            const int c1 = std::min(k1, c0 + 32);
            word acc = 0;
            for (int k = c0; k < c1; ++k) acc |= Ba[k] & Bb[k] & ~By[k];
            if (acc) return false;
          }
          return true;
        };
        auto seg = [&](int k0, int k1, bool withy) -> bool {  // [k0, k1) but word ky0
          if (k0 >= k1) return true;
          if (ky0 >= k0 && ky0 < k1)
            return withy ? run3(k0, ky0) && run3(ky0 + 1, k1) : run2(k0, ky0) && run2(ky0 + 1, k1);
          return withy ? run3(k0, k1) : run2(k0, k1);
        };
        cone = cone && seg(lo, yl, false) && seg(yl, yh, true) && seg(yh, hi, false);
      } else {
        const RowV vy = RB(y0);
        cone = !segs2_any(a, va, b, vb, lo, hi, [&](int k0, int k1, const word* Ba, const word* Bb) {
          for (int k = k0; k < k1; ++k) {
            const word x = Ba[k] & Bb[k] & m0(k);
            if (!x) continue;
            const long long p = word_pos(y0, k);
            if (p < 0 || (x & ~vy.d[vy.b + p])) return true;
          }
          return false;
        });
      }
      if (by_hint) ++fh_try; else ++fz_try;
      if (cone) {
        if (by_hint) ++fh_hit; else ++fz_hit;
        cs_last = -1;  // (not counted; certify_dyn stores the link before it needs the size)
        fast_cone = true;
        cs_stored = false;
        apex = y0;
        cand2 = y0;
        return S_CONE;
      }
      if (by_hint) {
        if (fh_try >= 1024 && fh_hit * 10 < fh_try * 6) fused_h_on = false;
      } else if (fz_try >= 1024 && fz_hit * 10 < fz_try * 6) fused_on = false;
    }
    return -1;
  }
  int static_check(int e, int& apex, int& cand2) {
    att_state = 0;
    const int a = eu[e], b = ev[e];
    const int h0 = ehint ? ehint[e] : -1;
    cur_hint = h0 >= 0 ? (h0 & ~HET_GEO) : -1;
    if (h0 >= 0 && (h0 & HET_GEO) && (qmask & ~3)) {  // v48: a geometric apex: the link at time s is a cone on it
      ++geo_hit;
      pre_bz = -1;
      cs_last = -1;
      fast_cone = true;
      cs_stored = false;
      apex = cur_hint;
      cand2 = cur_hint;
      return S_CONE;
    }
    pre_bz = -1;  // (v35: no candidate of an earlier certificate is carried over)
#ifdef HET_STATS
    z_s = ew[e];
#endif
    fast_cone = false;
    cs_stored = true;
    apex = -1;
    cand2 = -1;
    if ((fused_on || (cur_hint >= 0 && fused_hint && fused_h_on)) && (qmask & ~3)) {
      const int code = fused_test(a, b, apex, cand2);
      if (code >= 0) return code;
    }
    set_range_and_Cs(a, b);
    const int cs = cs_last;
    if (cs == 0) return S_EMPTY;
    if (!(qmask & ~1)) return S_OK;
    if (!(qmask & ~3)) {  // Q within {-1, 0}: connectivity
      int w = -1, scanned = 0;
      for (int x : ecc_order) {
        if (++scanned > 32) break;
        if (tb(Cs.data(), x)) { w = x; break; }
      }
      if (w < 0)
        for (int k = rlo; k < rhi; ++k)
          if (Cs[k]) { w = k * 64 + __builtin_ctzll(Cs[k]); break; }
      return absorb_connected(w) ? S_OK : S_FAIL;
    }
    int best_w, best_cov;
    int ap;
    if (cs <= pick_max) {
      // v27: the coverages of the endpoints' nearest neighbours one by one, stopping at the first apex
      // (v26 computed all of them first; the list, the first apex and the best candidate are unchanged)
      tmpi.clear();
      tmpc.clear();
      int bc = -1;
      if (cur_hint >= 0 && tb(Cs.data(), cur_hint)) {  // v42: the hint first
        const int cov = cover(cur_hint);
        tmpi.push_back(cur_hint);
        tmpc.push_back(cov);
        bc = cov;
        ++hz_try;
        hz_hit += cov == cs - 1;
        if (cov == cs - 1) {
          fast_cone = true;
          apex = cur_hint;
          cand2 = cur_hint;
          return S_CONE;
        }
      }
      for (int side = 0; side < 2; ++side) {
        const int* kn = knn + (size_t)(side ? b : a) * KNN;
        for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
          const int y = kn[i];
          if (!tb(Cs.data(), y)) continue;
          ++got;
          const int cov = cover(y);
          if (side == 0 && got == 1) { ++nz_try; nz_hit += cov == cs - 1; }
          tmpi.push_back(y);
          tmpc.push_back(cov);
          bc = std::max(bc, cov);
          if (cov == cs - 1) {  // the first apex of the list: v26 returned it too
            fast_cone = true;   // (the rest of the list is not built: v44's dynamic part takes apex and cand2 only)
            apex = y;
            cand2 = tmpi[0];
            return S_CONE;
          }
        }
      }
      pick_rest(a, b, cs, bc);
    } else {
      pick_candidates(a, b, cs);
    }
    ap = static_apex(best_w, best_cov, cs);
    if (!tmpi.empty()) cand2 = tmpi[0];
    if (ap >= 0) { apex = ap; return S_CONE; }
    apex = best_w;  // not an apex: best covering candidate, reused by the dynamic part
    if (adaptive && give_up()) { att_state = 2; return S_UNKNOWN; }
    att_state = 1;
    ++oac_try;
    central.assign(tmpi.begin(), tmpi.end());
    if (best_w >= 0) central.insert(central.begin(), best_w);
    flo = rlo;
    fhi = rhi;
    while (flo < fhi && !Cs[flo]) ++flo;
    while (fhi > flo && !Cs[fhi - 1]) --fhi;
    budget = 400000;
    reset_ovl();
    hint[0] = -1;
    pre_bz = best_w;  // best covering candidate and its coverage: acyc starts from them
    pre_bc = best_cov;
    if (acyc(Cs.data(), qmask, 0)) { ++oac_ok; return S_OK; }
    return budget < 0 ? S_UNKNOWN : S_FAIL;
  }

  // later changes of the link (static part already acyclic): exact event propagation
  int oac_events(int a, int b, double s) {
    (void)a; (void)b;
    late_fill();
    // certify_dyn already checked Kany when there are no late joiners.
    // v31: F, Kc and tmpS are written and read only over the active word range (v30: GW words each, cleared per
    // edge).  The late joiners lie in the words of Cs (both are taken from the rows of a and b over [rlo, rhi));
    // the range is widened to them anyway.  Cs is zero outside [rlo, rhi).
    if (Fm.size() < (size_t)GW) Fm.assign(GW, 0);
    flo = rlo; fhi = rhi;
    for (auto& L : late) { flo = std::min(flo, L.first >> 6); fhi = std::max(fhi, (L.first >> 6) + 1); }
    for (int k = flo; k < fhi; ++k) Fm[k] = Cs[k];
    for (auto& L : late) Fm[L.first >> 6] |= word(1) << (L.first & 63);
    while (flo < fhi && !Fm[flo]) ++flo;
    while (fhi > flo && !Fm[fhi - 1]) --fhi;
    if (flo >= fhi) return 1;
#ifdef HET_STATS
    ++z_oac; z_oacw += fhi - flo;
    for (int k = flo; k < fhi; ++k) z_oacm += pc(Fm[k]);
#endif
    budget = 400000;
    reset_ovl();
    // ---- later changes: late joiners and kept edges with value > s inside F
    ++tst;  // join times: late joiners are stamped, every other vertex of F joined by time s
    double last_join = s;
    for (auto& L : late) {
      tstamp[L.first] = tst;
      tjoin[L.first] = L.second;
      last_join = std::max(last_join, L.second);
    }
    auto tj = [&](int x) { return tstamp[x] == tst ? tjoin[x] : s; };
    // cone horizon: once a candidate w is adjacent to every vertex of the final link, the link is a cone
    // with apex w at every later time, so changes from then on need no check (and no overlay rows)
    double horizon = INF;
    {
      int tried = 0;
      for (int w : central) {
        if (tried >= 3 || horizon <= last_join) break;
        if (w < 0 || (w >> 6) < flo || (w >> 6) >= fhi || !tb(Fm.data(), w)) continue;
        ++tried;
        // Every candidate needs the same maximum join time (including
        // its own). Only neighbours reached through KB can increase it.
        double T0 = last_join;
        bool ok = true;
        const int ww = w >> 6;
        for (int k = flo; k < fhi && ok; ++k) {
          word x = Fm[k];
          if (k == ww) x &= ~(word(1) << (w & 63));
          if (!x) continue;
          const long long p = word_pos(w, k);
          if (p < 0) { ok = false; break; }  // members in a word that w's row does not store: not neighbours of w
          const long long o = rowb(w) + p;  // (B and KB share the layout)
          x &= ~Bd[o];  // neighbours already present at s, in one word
          if (x & ~KBd[o]) { ok = false; break; }
          while (x) {
            int bit = __builtin_ctzll(x);
            x &= x - 1;
            int y = k * 64 + bit;
            T0 = std::max(T0, wt(w, y));
            if (T0 >= horizon) { ok = false; break; }
          }
        }
        if (ok) horizon = std::min(horizon, T0);
      }
    }
    evs.clear();
    for (auto& L : late)
      if (L.second < horizon) evs.push_back({L.second, L.first, -1});
    // kept edges cd (value > s, below the horizon) inside F: KB rows intersected with F, d > c
    for (int k = flo; k < fhi; ++k) {
      word x = Fm[k] & Kanyd[k];
      while (x) {
        int bit = __builtin_ctzll(x);
        x &= x - 1;
        const int c = k * 64 + bit;
        const word first = bit < 63 ? (~word(0) << (bit + 1)) : word(0);  // in c's own word: the members after c
        if constexpr (!PK) if (KBnzd && use_nz) {
          // v45: only c's KB words that are not zero (KBnz: its row's positions [rb0[c] + k0, rb0[c] + k1))
          const int k0 = std::max(k, vlo[c]), k1 = std::min(fhi, vhi[c]);
          if (k0 >= k1) continue;
          const long long p0 = rb0[c] + k0, p1 = rb0[c] + k1;
          const word* kc = KBd + rb0[c];
          for (long long q = p0 >> 6, qe = (p1 - 1) >> 6; q <= qe; ++q) {
            word m = KBnzd[q];
            if (q == (p0 >> 6)) m &= ~word(0) << (p0 & 63);
            if (q == qe && (p1 & 63)) m &= ~(~word(0) << (p1 & 63));
            while (m) {
              const int k2 = (int)(q * 64 + __builtin_ctzll(m) - rb0[c]);
              m &= m - 1;
              word y = kc[k2] & Fm[k2];
              if (k2 == k) y &= first;
              while (y) {
                const int d = k2 * 64 + __builtin_ctzll(y);
                y &= y - 1;
                const double wv = wt(c, d);
                if (!(wv < horizon)) continue;
                need_ovl(c);
                need_ovl(d);
                if (wv > std::max(tj(c), tj(d))) evs.push_back({wv, c, d});
              }
            }
          }
          continue;
        }
        segs(c, RK(c), k, fhi, [&](int k0, int k1, const word* kc) {
          for (int k2 = k0; k2 < k1; ++k2) {
            word y = kc[k2] & Fm[k2];
            if (k2 == k) y &= first;
            while (y) {
              const int d = k2 * 64 + __builtin_ctzll(y);
              y &= y - 1;
              const double wv = wt(c, d);
              if (!(wv < horizon)) continue;
              need_ovl(c);
              need_ovl(d);
              if (wv > std::max(tj(c), tj(d))) evs.push_back({wv, c, d});
            }
          }
        });
      }
    }
    if (evs.empty()) return 1;
    if ((long long)evs.size() > 200000) return -1;
    std::sort(evs.begin(), evs.end(), [](const Ev& x, const Ev& y) {
      if (x.t != y.t) return x.t < y.t;
      return x.y < y.y;  // vertex joins first
    });
    if (Kc.size() < (size_t)GW) Kc.assign(GW, 0);
    if (tmpS.size() < (size_t)GW) tmpS.assign(GW, 0);
    for (int k = flo; k < fhi; ++k) Kc[k] = Cs[k];
    const bool cum = cumulative();
    auto setov = [&](int x, int y) { setov1(x, y); setov1(y, x); };
    auto apply = [&](const Ev& E, bool check) -> bool {
      bool ok = true;
      if (E.y < 0) {
        const int y = E.x;
        if (ovl_idx[y] >= 0) {  // kept edges yz with z already in the link, value <= join time
          segs(y, RK(y), flo, fhi, [&](int k0, int k1, const word* ky) {
            for (int q = k0; q < k1; ++q) {
              word z = ky[q] & Kc[q];
              while (z) {
                int b2 = __builtin_ctzll(z);
                z &= z - 1;
                int zz = q * 64 + b2;
                if (wt(y, zz) <= E.t) setov(y, zz);
              }
            }
          });
        }
        if (check) {
          bool empty = true;
          for (int q = flo; q < fhi && empty; ++q) empty = (Kc[q] == 0);
          if (!empty) {
            and_row(tmpS.data(), y, R(y), Kc.data(), flo, fhi);
            hint[1] = y;
            ok = acyc(tmpS.data(), qmask >> 1, 1);
          }
        }
        Kc[y >> 6] |= word(1) << (y & 63);
      } else {
        if (check) {
          // the common neighbourhood lies in the words stored in both rows
          if constexpr (!PK) {  // windows: v31's loops
            const RowV vc = R(E.x), vd = R(E.y);
            const word* rc = vc.d + vc.b;
            const word* rd = vd.d + vd.b;
            const int p = std::min(fhi, std::max(flo, std::max(vlo[E.x], vlo[E.y])));
            const int q = std::max(p, std::min(fhi, std::min(vhi[E.x], vhi[E.y])));
            for (int k = flo; k < p; ++k) tmpS[k] = 0;
            for (int k = p; k < q; ++k) tmpS[k] = rc[k] & rd[k] & Kc[k];
            for (int k = q; k < fhi; ++k) tmpS[k] = 0;
          } else {
            int prev = flo;
            word* ts = tmpS.data();
            const word* kc = Kc.data();
            segs2(E.x, R(E.x), E.y, R(E.y), flo, fhi, [&](int k0, int k1, const word* rc, const word* rd) {
              for (int k = prev; k < k0; ++k) ts[k] = 0;
              for (int k = k0; k < k1; ++k) ts[k] = rc[k] & rd[k] & kc[k];
              prev = k1;
            });
            for (int k = prev; k < fhi; ++k) ts[k] = 0;
          }
          hint[1] = E.x;
          ok = acyc(tmpS.data(), qmask >> 2, 1);
        }
        setov(E.x, E.y);
      }
      return ok;
    };
    size_t i = 0;
    while (i < evs.size()) {
      size_t j = i + 1;
      while (j < evs.size() && evs[j].t == evs[i].t) ++j;
      bool ok = true;
      if (j == i + 1) {
        ok = apply(evs[i], true);
        if (!ok && !cum && budget >= 0) { hint[0] = -1; ok = acyc(Kc.data(), qmask, 0); }  // single degree: re-check state
      } else {  // simultaneous changes: apply all, then check the new state
        for (size_t k = i; k < j; ++k) apply(evs[k], false);
        hint[0] = -1;
        ok = acyc(Kc.data(), qmask, 0);
      }
      if (!ok) return budget < 0 ? -1 : 0;
      i = j;
    }
    return 1;
  }

  // dynamic part, run in the sequential pass with the true B / KB.  recompute: redo the static
  // part here (inline mode, or a tie group whose earlier kept members are still present in B)
  // vertices that join the link of ab after time s (kept edges at a or b), with their join times -> late;
  // none when neither a nor b has a kept edge (Kany)
  // v34: the join times of the late joiners are computed when they are first needed (late_t; NaN until then): the
  // apex of a cone usually is a neighbour of a joiner already at time s, and then its join time is not needed
  int late_a = -1, late_b = -1;
  inline double late_t(size_t i) {
    double& t = late[i].second;
    if (std::isnan(t)) {
      // (v45: a kept edge's value is above s and an edge in B is at most s: the kept one(s) decide)
      const int y = late[i].first, f = late_kf[i];
      t = f == 1 ? wt(late_a, y) : f == 2 ? wt(late_b, y) : std::max(wt(late_a, y), wt(late_b, y));
    }
    return t;
  }
  void late_fill() {
    for (size_t i = 0; i < late.size(); ++i) late_t(i);
  }
  // present_by(x, joiner i, its join time)
  inline bool apex_ok(int x, size_t i) {
    const int y = late[i].first;
    const long long p = word_pos(x, y >> 6);
    if (p < 0) return false;
    const long long o = rowb(x) + p;
    if ((Bd[o] >> (y & 63)) & 1) return true;
    return ((KBd[o] >> (y & 63)) & 1) && wt(x, y) <= late_t(i);
  }
  void collect_late(int a, int b, int lo, int hi, bool cold = false) {
    late.clear();
    late_kf.clear();
    late_a = a;
    late_b = b;
    if (!tb(Kanyd, a) && !tb(Kanyd, b)) return;
    // (v34: the words [k0, k1) four at a time with AVX2, the bits taken only from a group with a joiner; the same
    // joiners in the same order)
    // v45: the B words are read only where KB of a or b is not zero (a joiner has a kept edge at a or b); every
    // joiner records which of its two edges are kept (late_kf: 1 at a, 2 at b), so that its join time needs the
    // value of the kept edges only
    auto scan = [&](int k0, int k1, const word* Ba, const word* Bb, const word* Ka, const word* Kb) {
      auto one = [&](int k) {
        const word ka = Ka[k], kb = Kb[k];
        if (!(ka | kb)) return;
        const word ba = Ba[k], bb = Bb[k];
        word x = (ka & (bb | kb)) | (ba & kb);
        while (x) {
          int bit = __builtin_ctzll(x);
          x &= x - 1;
          int y = k * 64 + bit;
          if (y == a || y == b) continue;
          late.push_back({y, std::numeric_limits<double>::quiet_NaN()});
          late_kf.push_back((uint8_t)(((ka >> bit) & 1) | (((kb >> bit) & 1) << 1)));
        }
      };
      int k = k0;
#ifdef __AVX2__
      if (!(cold && scan_kb_first))  // (rows just read for the link: the v34 scan)
        for (; k + 4 <= k1; k += 4) {
          const __m256i ka = _mm256_loadu_si256((const __m256i*)(Ka + k)), kb = _mm256_loadu_si256((const __m256i*)(Kb + k));
          const __m256i ba = _mm256_loadu_si256((const __m256i*)(Ba + k)), bb = _mm256_loadu_si256((const __m256i*)(Bb + k));
          const __m256i x = _mm256_or_si256(_mm256_and_si256(ka, _mm256_or_si256(bb, kb)), _mm256_and_si256(ba, kb));
          if (!_mm256_testz_si256(x, x))
            for (int t = k; t < k + 4; ++t) one(t);
        }
      else
        for (; k + 4 <= k1; k += 4) {
          const __m256i ka = _mm256_loadu_si256((const __m256i*)(Ka + k)), kb = _mm256_loadu_si256((const __m256i*)(Kb + k));
          const __m256i kk = _mm256_or_si256(ka, kb);
          if (_mm256_testz_si256(kk, kk)) continue;
          for (int t = k; t < k + 4; ++t) one(t);
        }
#endif
      for (; k < k1; ++k) one(k);
    };
    if constexpr (!PK) {  // windows: [lo, hi) lies in both (v31)
      const word *Ba = Bd + rb0[a], *Bb = Bd + rb0[b], *Ka = KBd + rb0[a], *Kb = KBd + rb0[b];
      if (KBnzd && use_nz && nz_late && hi - lo > 32) {
        // v47: only the words where KB of a or b is not zero (the KBnz bits of both rows over [lo, hi)), in increasing
        // order: the same joiners in the same order, without reading the KB rows' zero words (a vertex keeps a dozen
        // edges of its hundreds: the scan read 2 x 139 KB words per edge of the dense cube, mostly zero)
        const long long pa = rb0[a] + lo, pq = rb0[b] + lo;
        const int len = hi - lo;
        for (int t = 0; t < len; t += 64) {
          word m = nz_bits(pa + t) | nz_bits(pq + t);
          if (len - t < 64) m &= (word(1) << (len - t)) - 1;
          while (m) {
            const int k = lo + t + __builtin_ctzll(m);
            m &= m - 1;
            const word ka = Ka[k], kb = Kb[k];
            if (!(ka | kb)) continue;
            word x = (ka & (Bb[k] | kb)) | (Ba[k] & kb);
            while (x) {
              int bit = __builtin_ctzll(x);
              x &= x - 1;
              int y = k * 64 + bit;
              if (y == a || y == b) continue;
              late.push_back({y, std::numeric_limits<double>::quiet_NaN()});
              late_kf.push_back((uint8_t)(((ka >> bit) & 1) | (((kb >> bit) & 1) << 1)));
            }
          }
        }
        return;
      }
      scan(lo, hi, Ba, Bb, Ka, Kb);
      return;
    }
    // the joiners are neighbours of both: words stored in both rows (B and KB share the layout); v34: word by word
    (void)lo;
    (void)hi;
    const word *Ba = Bd + pb[a], *Bb = Bd + pb[b], *Ka = KBd + pb[a], *Kb = KBd + pb[b];
    words2(a, b, [&](int k, long long oa, long long ob) {
      const word ka = Ka[oa], kb = Kb[ob];
      if (!(ka | kb)) return;
      word x = (ka & (Bb[ob] | kb)) | (Ba[oa] & kb);
      while (x) {
        int bit = __builtin_ctzll(x);
        x &= x - 1;
        int y = k * 64 + bit;
        if (y == a || y == b) continue;
        late.push_back({y, std::numeric_limits<double>::quiet_NaN()});
        late_kf.push_back((uint8_t)(((ka >> bit) & 1) | (((kb >> bit) & 1) << 1)));
      }
    });
  }
  // A dominated edge stays removable if every vertex joining its link
  // later is already adjacent to the same apex (Glisse & Pritam, SoCG
  // 2022, shifting and trimming). Check this sufficient condition in
  // place, without materializing the list of join events. Missing bits
  // still get the regular test, which also considers later apex edges.
  inline bool covered_late(int a, int b, int z, int lo, int hi) const {
    if constexpr (PK) return false;
    if (!dense_wt || z < 0 || lo < vlo[z] || hi > vhi[z]) return false;
    if (!tb(Kanyd, a) && !tb(Kanyd, b)) return true;
    const word *ba = Bd + rb0[a], *bb = Bd + rb0[b], *bz = Bd + rb0[z];
    const word *ka = KBd + rb0[a], *kb = KBd + rb0[b];
    int k = lo;
#ifdef __AVX2__
    for (; k + 4 <= hi; k += 4) {
      auto read = [k](const word* p) { return _mm256_loadu_si256((const __m256i*)(p + k)); };
      const __m256i u = read(ka), v = read(kb);
      if (_mm256_testc_si256(read(bz), _mm256_or_si256(u, v))) continue;
      const __m256i late_bits = _mm256_or_si256(_mm256_and_si256(u, _mm256_or_si256(read(bb), v)),
                                                _mm256_and_si256(read(ba), v));
      if (!_mm256_testc_si256(read(bz), late_bits)) return false;
    }
#endif
    for (; k < hi; ++k)
      if (((ka[k] & (bb[k] | kb[k])) | (ba[k] & kb[k])) & ~bz[k]) return false;
    return true;
  }
  bool certify_dyn(int e, int code, int apex, int cand2, bool recompute) {
    const int a = eu[e], b = ev[e];
    const double s = ew[e];
    bool have_late = false, cone_failed = false;
    if (recompute) {
      code = static_check(e, apex, cand2);
      if (code == S_CONE && !cs_stored) {
        // v28: the fused test found the apex without storing the link: confirm it from the late joiners as
        // below, and store the link only when the apex misses one
        int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
        if (hi < lo) hi = lo;
        if (covered_late(a, b, apex, lo, hi)) { ++st[3]; return true; }
        collect_late(a, b, lo, hi);
        have_late = true;
        bool ok = true;
        for (size_t i = 0; i < late.size(); ++i)
          if (!apex_ok(apex, i)) { ok = false; break; }
        if (ok) { ++st[3]; return true; }
        cone_failed = true;
        set_range_and_Cs(a, b);
      }
    } else if (v45_short && (code == S_FAIL || code == S_UNKNOWN) && (qmask & ~3)) {
      // v45: the walkers' static part failed: kept whatever the joiners (the link and the joiners were computed for
      // nothing; the same counts)
      ++st[code == S_FAIL ? 7 : 6];
      return false;
    } else if (v45_short && code == S_EMPTY && need(-1)) {
      // v45: an empty static link with H0 asked: kept; only the joiners decide which count (no link needed)
      int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi < lo) hi = lo;
      collect_late(a, b, lo, hi, true);
      ++st[late.empty() ? 2 : 7];
      return false;
    } else if (code == S_CONE) {
      // v27: a cone at time s stays certified if the apex is joined to every late joiner by its join time;
      // the link itself is computed only when it is not (then everything as before, without repeating
      // this check)
      int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi < lo) hi = lo;
      if (covered_late(a, b, apex, lo, hi)) { ++st[3]; return true; }
      collect_late(a, b, lo, hi, true);
      have_late = true;  // (the same range as set_range_and_Cs below)
      bool ok = true;
      for (size_t i = 0; i < late.size(); ++i)
        if (!apex_ok(apex, i)) { ok = false; break; }
      if (ok) { ++st[3]; return true; }
      cone_failed = true;
      set_range_and_Cs(a, b);
    } else set_range_and_Cs(a, b);
    const int cs = cs_last;
    if (v45_short && (code == S_FAIL || code == S_UNKNOWN) && (qmask & ~3)) { ++st[code == S_FAIL ? 7 : 6]; return false; }  // (v45)
    if (!have_late) collect_late(a, b, rlo, rhi);
    int m_total = cs + (int)late.size();
    if (m_total == 0) { ++st[2]; return !need(-1); }
    if (cs == 0 && need(-1)) { ++st[7]; return false; }
    if (!(qmask & ~1)) return true;
    if (!(qmask & ~3)) {
      if (code != S_OK) { ++st[7]; return false; }
      if (late_connected_p1()) { ++st[4]; return true; }
      ++st[7];
      return false;
    }
    if (code == S_FAIL) { ++st[7]; return false; }
    if (code == S_UNKNOWN) { ++st[6]; return false; }
    if (code == S_CONE && !cone_failed) {
      bool ok = true;
      for (size_t i = 0; i < late.size(); ++i)
        if (!apex_ok(apex, i)) { ok = false; break; }
      if (ok) { ++st[3]; return true; }
    }
    if (late.empty()) {  // no joiner and at most one vertex of Cs with kept edges: nothing changes
      int c2 = 0;
      for (int k = rlo; k < rhi && c2 < 2; ++k) c2 += pc(Cs[k] & Kanyd[k]);
      if (c2 < 2) { ++st[5]; return true; }
    }
    central.clear();
    if (cs > 0) {
      // v44: the static part's apex (or best covering candidate) and its second candidate, in every mode: the walkers
      // hand over these two, and one thread and the out-of-order pass now take the same (v36-v43: their whole list,
      // so a walker segment could decide an edge otherwise, and the hybrid's schedule follows the clock)
      if (cand2 >= 0) central.push_back(cand2);
      if (apex >= 0) central.insert(central.begin(), apex);
    }
    int res = oac_events(a, b, s);
    if (res > 0) { ++st[5]; return true; }
    if (res < 0) ++st[6];
    else ++st[7];
    return false;
  }

  // ===================================================================== v34: the link in local indices
  // A certificate works inside one vertex set: the link Cs at time s (static part), or F = Cs plus the late joiners
  // (dynamic part).  v33 kept every set of the certificate as a bitset over the global word range of that set -- the
  // windows of the endpoints, about 800 words per link at 10^6 points for 14 members -- and every step (coverage,
  // sweeps, attachment, events) walked that range.  Here the members are numbered 0..lm-1 in increasing order (the
  // universe lu); a subset is a bitset of lW = ceil(lm / 64) words (one for links of up to 64 members); the edges among
  // members are local rows, made from the packed rows by PEXT on the few global words of the universe.  Every choice
  // (candidates, picks, sweep and attachment orders, events) and every budget charge is the one of the global code:
  // members are visited in increasing order, and the charges that counted global words (fhi - flo, the word of the
  // first neighbour found) are computed from the members' words.  HET_LOCAL=0 runs the v33 code (tests).
  vector<int> lu;               // the universe: members, increasing (lu[0..lm))
  int lm = 0, lW = 1;
  vector<int> lwk, lwb;         // the global words of the universe (increasing), local index of their first member
  vector<word> lwm;             // the universe's bits in those words
  int lnw = 0;
  vector<word> lrow, lkrow;     // local rows: B (+ kept edges activated by events), KB
  vector<uint8_t> lflag;        // per member: 1 B row made, 2 KB row made, 4 has kept edges below the horizon
  vector<uint64_t> lmap;        // global vertex -> (stamp << 32) | local index, for the current universe
  uint32_t lstamp = 0;
  vector<word> lbuf, lS, lKc, lT, lF;
  vector<int> lcs, lL;          // the static link's members (kept while the dynamic universe is built); joiners
  vector<std::pair<int, int>> lpairs;  // v49: kept edges inside F (local indices), before their values are read
  // the bits of x at the set bits of msk, packed (PEXT where it is fast)
  static inline word pext64(word x, word msk) {
#ifdef __BMI2__
    if (het_fast_pext) return _pext_u64(x, msk);
#endif
    word r = 0;
    int k = 0;
    while (msk) {
      const int bt = __builtin_ctzll(msk);
      msk &= msk - 1;
      r |= ((x >> bt) & 1) << k++;
    }
    return r;
  }
  // the universe lu[0..m) (its word index lwk / lwb / lwm made): sizes, scratch, the member map (unless the caller
  // wrote it: mapped)
  void l_setup(int m, bool mapped = false) {
    lm = m;
    lW = std::max(1, (m + 63) >> 6);
    const size_t need = (size_t)std::max(m, 1) * lW;
    if (lrow.size() < need + 1) { lrow.resize(need + 1); lkrow.resize(need + 1); }  // (+1: l_fill's spill word)
    if ((int)lflag.size() < m) lflag.resize(m);
    if (m) std::memset(lflag.data(), 0, (size_t)m);
    const size_t sw = (size_t)lW;
    if (lS.size() < sw + 1) { lS.resize(sw + 1); lKc.resize(sw + 1); lT.resize(sw + 1); lF.resize(sw + 1); }
    if (lbuf.size() < 40 * 4 * sw) lbuf.resize(40 * 4 * sw);
    if (mapped) return;
    const uint64_t st0 = l_stamp();
    for (int i = 0; i < m; ++i) lmap[lu[i]] = st0 | (uint32_t)i;
  }
  inline uint64_t l_stamp() {  // a new stamp for the member map
    if (lmap.empty()) lmap.assign(n, 0);
    if (++lstamp == 0) { std::fill(lmap.begin(), lmap.end(), 0); lstamp = 1; }
    return (uint64_t)lstamp << 32;
  }
  // the word index of lu[0..m) (members increasing), then l_setup
  void l_universe(int m) {
    if ((int)lwk.size() < m + 1) { lwk.resize(m + 1); lwb.resize(m + 1); lwm.resize(m + 1); }
    lnw = 0;
    for (int i = 0; i < m; ++i) {
      const int k = lu[i] >> 6;
      if (lnw == 0 || lwk[lnw - 1] != k) { lwk[lnw] = k; lwb[lnw] = i; lwm[lnw] = 0; ++lnw; }
      lwm[lnw - 1] |= word(1) << (lu[i] & 63);
    }
    l_setup(m);
  }
  // local index of global vertex y, or -1
  inline int l_idx(int y) const {
    const uint64_t v = lmap[y];
    return (uint32_t)(v >> 32) == lstamp ? (int)(uint32_t)v : -1;
  }
  // the members adjacent to global vertex x in the payload row v (B or KB)
  // word k of row x in the payload array d; a word the row does not store reads d[0], which is zero in B and KB (the
  // unused words before the rows)
  struct RowCur {
    const Ctx* c;
    int x;
    const word* d;
    long long b;
    RowCur(const Ctx* c_, int x_, RowV v) : c(c_), x(x_), d(v.d), b(v.b) {}
    inline word at(int k) {
      if constexpr (!PK) {
        const bool in = k >= c->vlo[x] && k < c->vhi[x];
        return d[in ? b + k : 0];
      } else {
        // (no test for a new chunk: the entry is read every time, without a branch)
        const long long e0 = c->coff[x], e = e0 + ((k >> 6) - c->c0[x]);
        const bool in = (unsigned long long)(e - e0) < (unsigned long long)(c->coff[x + 1] - e0);
        const long long ee = in ? e : 0;
        const word mm = in ? c->cmask[ee] : 0;
        const int j = k & 63;
        return d[((mm >> j) & 1) ? b + c->crank[ee] + pc(mm & ((word(1) << j) - 1)) : 0];
      }
    }
  };
  // (the bits of universe word q go to local positions lwb[q].. ; a word that crosses a 64-bit boundary spills into the
  // next local word, which exists exactly when it has members -- the row has one word of slack after it for the
  // zero spill of the last word)
  // v49: q0 > 0 fills the universe words from q0 on only (members lwb[q0].. ; dst's words from lwb[q0] >> 6 are
  // written, the ones before are left as they are)
  void l_fill(word* dst, int x, RowV v, int q0 = 0) const {
    for (int t = q0 ? (lwb[q0] >> 6) : 0; t < lW; ++t) dst[t] = 0;
    const int* wk = lwk.data();
    const int* wb = lwb.data();
    const word* wm = lwm.data();
    auto put = [&](int q, word w) {
      const word bits = pext64(w, wm[q]);
      const int b0 = wb[q], s0 = b0 & 63;
      dst[b0 >> 6] |= bits << s0;
      dst[(b0 >> 6) + 1] |= (bits >> 1) >> (63 - s0);
    };
    if constexpr (!PK) {  // windows: the universe words inside x's window, read directly
      int q = q0, q1 = lnw;
      const int lo = vlo[x], hi = vhi[x];
      while (q < q1 && wk[q] < lo) ++q;
      while (q1 > q && wk[q1 - 1] >= hi) --q1;
      const word* r = v.d + v.b;
      for (; q < q1; ++q) put(q, r[wk[q]]);
    } else {
      // v49: the universe's words chunk by chunk: x's chunk entry, mask and rank once per chunk, and only the words x
      // stores (the others are zero: dst is cleared); v34-v48 looked every word up from the row's index (RowCur)
      const long long e0 = coff[x], ne = coff[x + 1] - e0;
      const int cc0 = c0[x];
      const word* base = v.d + v.b;
      int q = q0;
      while (q < lnw) {
        const int ch = wk[q] >> 6;
        const long long e = (long long)(ch - cc0);
        if ((unsigned long long)e >= (unsigned long long)ne) {
          do ++q; while (q < lnw && (wk[q] >> 6) == ch);
          continue;
        }
        const word mm = cmask[e0 + e];
        const word* pr = base + crank[e0 + e];
        do {
          const int j = wk[q] & 63;
          if ((mm >> j) & 1) put(q, pr[pc(mm & ((word(1) << j) - 1))]);
          ++q;
        } while (q < lnw && (wk[q] >> 6) == ch);
      }
    }
  }
  inline word* l_row(int i) {  // B part, plus the kept edges set by events (dynamic part)
    word* r = &lrow[(size_t)i * lW];
    if (!(lflag[i] & 1)) { l_fill(r, lu[i], RB(lu[i])); lflag[i] |= 1; }
    return r;
  }
  inline const word* l_krow(int i) {
    word* r = &lkrow[(size_t)i * lW];
    if (!(lflag[i] & 2)) { l_fill(r, lu[i], RK(lu[i])); lflag[i] |= 2; }
    return r;
  }
  inline int l_count(const word* S) const {
    int c = 0;
    for (int t = 0; t < lW; ++t) c += pc(S[t]);
    return c;
  }
  inline bool l_in(const word* S, int i) const { return (S[i >> 6] >> (i & 63)) & 1; }
  inline int l_next(const word* S, int i) const {  // the smallest member >= i, or -1
    if (i >= lm) return -1;
    int t = i >> 6;
    word x = S[t] & (~word(0) << (i & 63));
    while (true) {
      if (x) return t * 64 + __builtin_ctzll(x);
      if (++t >= lW) return -1;
      x = S[t];
    }
  }
  inline int l_next_andnot(const word* A, const word* Bm, int i) const {  // the smallest member >= i of A & ~Bm, or -1
    if (i >= lm) return -1;
    int t = i >> 6;
    word x = (A[t] & ~Bm[t]) & (~word(0) << (i & 63));
    while (true) {
      if (x) return t * 64 + __builtin_ctzll(x);
      if (++t >= lW) return -1;
      x = A[t] & ~Bm[t];
    }
  }
  inline int l_last(const word* S) const {
    for (int t = lW - 1; t >= 0; --t)
      if (S[t]) return t * 64 + 63 - __builtin_clzll(S[t]);
    return -1;
  }
  inline int l_lowest_and(const word* x, const word* y) const {  // the smallest member of x & y, or -1
    for (int t = 0; t < lW; ++t)
      if (x[t] & y[t]) return t * 64 + __builtin_ctzll(x[t] & y[t]);
    return -1;
  }
  inline int l_wd(int i) const { return lu[i] >> 6; }  // global word of member i
  // the first local index whose global word is >= k
  inline int l_from_word(int k) const {
    int lo = 0, hi = lnw;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (lwk[mid] < k) lo = mid + 1; else hi = mid;
    }
    return lo == lnw ? lm : lwb[lo];
  }
  inline word* lb(int depth, int k) { return &lbuf[((size_t)depth * 4 + k) * lW]; }
  inline void l_full(word* S) const {  // all members
    for (int t = 0; t < lW; ++t) S[t] = 0;
    for (int i = 0; i < lm; i += 64) {
      const int c = std::min(64, lm - i);
      S[i >> 6] = c == 64 ? ~word(0) : ((word(1) << c) - 1);
    }
  }

  // the link at time s (common neighbours of a and b in B): its words (as set_range_and_Cs: rlo / rhi, cs_last); then
  // l_members makes it the universe
  void l_scan(int a, int b) {
    int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
    if (hi < lo) hi = lo;
    rlo = lo;
    rhi = hi;
    // one pass over the words stored in both rows keeps the nonzero ones (word, bits): every word is written, the slot
    // advances only past a nonzero one (AVX2: four words at a time, the nonzero lanes moved to the front)
    if ((int)lwk.size() < hi - lo + 5) { lwk.resize(hi - lo + 5); lwb.resize(hi - lo + 5); lwm.resize(hi - lo + 5); }
    int nw = 0;
    int* wk = lwk.data();
    int* wb = lwb.data();
    word* wm = lwm.data();
    if constexpr (PK) {
      const word* Ba = Bd + pb[a];
      const word* Bb = Bd + pb[b];
      int q = 0;
      words2(a, b, [&](int k, long long oa, long long ob) {
        const word x = Ba[oa] & Bb[ob];
        wk[q] = k;
        wm[q] = x;
        q += (x != 0);
      });
      nw = q;
    } else
    segs2(a, RB(a), b, RB(b), lo, hi, [&](int k0, int k1, const word* Ba, const word* Bb) {
      int q = nw, k = k0;
#ifdef __AVX2__
      const __m256i zero = _mm256_setzero_si256();
      for (; k + 4 <= k1; k += 4) {
        const __m256i x = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(Ba + k)),
                                           _mm256_loadu_si256((const __m256i*)(Bb + k)));
        const int msk = 15 & ~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, zero)));
        _mm256_storeu_si256((__m256i*)(wm + q),
                            _mm256_permutevar8x32_epi32(x, _mm256_load_si256((const __m256i*)het_lane_lut.p64[msk])));
        _mm_storeu_si128((__m128i*)(wk + q),
                         _mm_add_epi32(_mm_set1_epi32(k), _mm_load_si128((const __m128i*)het_lane_lut.p32[msk])));
        q += __builtin_popcount((unsigned)msk);
      }
#endif
      for (; k < k1; ++k) {
        const word x = Ba[k] & Bb[k];
        wk[q] = k;
        wm[q] = x;
        q += (x != 0);
      }
      nw = q;
    });
    lnw = nw;
    int cnt = 0;
    for (int q = 0; q < nw; ++q) { wb[q] = cnt; cnt += pc(wm[q]); }
    cs_last = cnt;
  }
  // y in the link, from its words (before the members are listed)
  inline bool l_inwords(int y) const {
    const int k = y >> 6;
    if (lnw == 0) return false;
    const int* p = lwk.data();
    int len = lnw;
    while (len > 1) {  // (the halving without a data-dependent branch: p moves by a conditional add)
      const int half = len >> 1;
      p += (p[half - 1] < k) ? half : 0;
      len -= half;
    }
    const int q = (int)(p - lwk.data());
    return *p == k && ((lwm[q] >> (y & 63)) & 1);
  }
  // the members of the scanned link (lu, the member map, the universe)
  void l_members() {
    const int nw = lnw, cnt = cs_last;
    const int* wk = lwk.data();
    const word* wm = lwm.data();
    int* u = nullptr;
    // the members: the first two bits of every word without a branch (a word of the link mostly has one or two), a
    // loop for the rest (u has 2 words of slack)
    if ((int)lu.size() < cnt + 2) lu.resize(cnt + 2);
    u = lu.data();
    for (int q = 0, i = 0; q < nw; ++q) {
      word x = wm[q];
      const int base = wk[q] * 64;
#ifdef __BMI__
      u[i] = base + (int)_tzcnt_u64(x);
      x &= x - 1;
      u[i + 1] = base + (int)_tzcnt_u64(x);  // (64 past the word when x has one bit: overwritten or past the end)
      i += 1 + (x != 0);
      x &= x - 1;
#endif
      while (x) {
        u[i++] = base + __builtin_ctzll(x);
        x &= x - 1;
      }
    }
    const uint64_t st0 = l_stamp();
    uint64_t* mp = lmap.data();
    for (int i = 0; i < cnt; ++i) mp[u[i]] = st0 | (uint32_t)i;
    l_setup(cnt, true);
  }
  void l_link(int a, int b) {
    l_scan(a, b);
    l_members();
  }
  // members adjacent to member y (global), counted on the universe's words without making y's local row
  inline int l_cover(int y) const {
    const RowV v = RB(y);
    const int* wk = lwk.data();
    const word* wm = lwm.data();
    int cov = 0;
    if constexpr (!PK) {
      int q = 0, q1 = lnw;
      const int lo = vlo[y], hi = vhi[y];
      while (q < q1 && wk[q] < lo) ++q;
      while (q1 > q && wk[q1 - 1] >= hi) --q1;
      const word* r = v.d + v.b;
      for (; q < q1; ++q) cov += pc(wm[q] & r[wk[q]]);
    } else {  // (v49: chunk by chunk, as l_fill)
      const long long e0 = coff[y], ne = coff[y + 1] - e0;
      const int cc0 = c0[y];
      const word* base = v.d + v.b;
      int q = 0;
      while (q < lnw) {
        const int ch = wk[q] >> 6;
        const long long e = (long long)(ch - cc0);
        if ((unsigned long long)e >= (unsigned long long)ne) {
          do ++q; while (q < lnw && (wk[q] >> 6) == ch);
          continue;
        }
        const word mm = cmask[e0 + e];
        const word* pr = base + crank[e0 + e];
        do {
          const int j = wk[q] & 63;
          if ((mm >> j) & 1) cov += pc(wm[q] & pr[pc(mm & ((word(1) << j) - 1))]);
          ++q;
        } while (q < lnw && (wk[q] >> 6) == ch);
      }
    }
    return cov;
  }
  // first_members: the lowest member of each of the first two global words with members
  void l_first_members() {
    for (int q = 0; q < lnw && q < 2; ++q) { tmpi.push_back(lu[lwb[q]]); tmpc.push_back(-1); }
  }
  int l_endpoint_neighbours(int a, int b, bool score) {
    int bc = -1;
    for (int side = 0; side < 2; ++side) {
      const int* kn = knn + (size_t)(side ? b : a) * KNN;
      for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
        const int y = kn[i];
        if (l_idx(y) < 0) continue;
        int cov = -1;
        if (score) {
          cov = l_cover(y);
          bc = std::max(bc, cov);
        }
        tmpi.push_back(y);
        tmpc.push_back(cov);
        ++got;
      }
    }
    return bc;
  }
  void l_pick_rest(int a, int b, int cs, int bc) {
    if (bc < cs - 1 - std::max(2, cs / 16)) {
      double bj[4] = {INF, INF, INF, INF};
      int by[4] = {-1, -1, -1, -1};
      const double* Wa = dense_wt ? &Wt[(size_t)a * n] : nullptr;
      const double* Wb = dense_wt ? &Wt[(size_t)b * n] : nullptr;
      int pa = dense_wt ? 0 : rp[a], pb = dense_wt ? 0 : rp[b];
      for (int i = 0; i < lm; ++i) {
        const int y = lu[i];
        double j;
        if (dense_wt) j = std::max(Wa[y], Wb[y]);
        else {
          while (rc[pa] < y) ++pa;
          while (rc[pb] < y) ++pb;
          j = std::max(rv[pa], rv[pb]);
        }
        if (j < bj[3]) {
          int p = 3;
          while (p > 0 && bj[p - 1] > j) { bj[p] = bj[p - 1]; by[p] = by[p - 1]; --p; }
          bj[p] = j;
          by[p] = y;
        }
      }
      for (int i = 0; i < 4; ++i) if (by[i] >= 0) { tmpi.push_back(by[i]); tmpc.push_back(-1); }
    }
    l_first_members();
  }
  void l_pick_candidates(int a, int b, int cs) {
    tmpi.clear();
    tmpc.clear();
    const bool hin = cur_hint >= 0 && l_idx(cur_hint) >= 0;  // v42: the edge's hint first
    if (cs <= pick_max) {
      int bc = -1;
      if (hin) {
        bc = l_cover(cur_hint);
        tmpi.push_back(cur_hint);
        tmpc.push_back(bc);
      }
      bc = std::max(bc, l_endpoint_neighbours(a, b, true));
      l_pick_rest(a, b, cs, bc);
    } else {
      if (hin) { tmpi.push_back(cur_hint); tmpc.push_back(-1); }
      int found = 0, scanned = 0;
      for (int x : ecc_order) {
        if (++scanned > 128 || found >= 3) break;
        if (l_idx(x) >= 0) { tmpi.push_back(x); tmpc.push_back(-1); ++found; }
      }
      l_endpoint_neighbours(a, b, false);
      l_first_members();
    }
  }
  int l_static_apex(int& best_w, int& best_cov, int cs) {
    best_w = -1;
    best_cov = -1;
    for (size_t ci = 0; ci < tmpi.size(); ++ci) {
      const int w = tmpi[ci];
      bool dup = false;
      for (size_t cj = 0; cj < ci; ++cj) dup |= (tmpi[cj] == w);
      if (dup) continue;
      int cov = tmpc[ci];
      if (cov < 0) cov = l_cover(w);
      if (cov > best_cov) { best_cov = cov; best_w = w; }
      if (cov == cs - 1) return w;
    }
    return -1;
  }
  // absorb_connected on the static universe
  bool l_absorb_connected(int w) {
    const int iw = l_idx(w);
    word* core = lS.data();
    word* rest = lT.data();
    word* fail = lF.data();
    const word* rw = l_row(iw);
    l_full(rest);
    for (int t = 0; t < lW; ++t) { core[t] = rest[t] & rw[t]; rest[t] &= ~rw[t]; fail[t] = 0; }
    core[iw >> 6] |= word(1) << (iw & 63);
    rest[iw >> 6] &= ~(word(1) << (iw & 63));
    if (!l_count(rest)) return true;
    bool absorbed_since_fail = false;
    int k0 = rlo, nfail = 0;
    while (true) {
      // (as v33: the lowest unreached, untried member in a word >= k0; k0 <- its word)
      const int x = l_next_andnot(rest, fail, l_from_word(k0));
      if (x >= 0) k0 = l_wd(x);
      if (x < 0) {
        if (!nfail) return true;
        if (!absorbed_since_fail) return false;
        nfail = 0;
        for (int t = 0; t < lW; ++t) fail[t] = 0;
        absorbed_since_fail = false;
        k0 = rlo;
        continue;
      }
      const int z = l_lowest_and(l_row(x), core);
      if (z < 0) { fail[x >> 6] |= word(1) << (x & 63); ++nfail; continue; }
      const word* rz = l_row(z);
      for (int t = 0; t < lW; ++t) {
        const word add = rest[t] & rz[t];
        core[t] |= add;
        rest[t] &= ~add;
      }
      absorbed_since_fail = true;
    }
  }
  // late joiners on the static universe (p = 1)
  bool l_late_connected_p1() {
    if (late.empty()) return true;
    late_fill();
    std::sort(late.begin(), late.end(),
              [](const std::pair<int, double>& x, const std::pair<int, double>& y) { return x.second < y.second; });
    const int L = (int)late.size();
    uf.resize(L + 1);
    for (int i = 0; i <= L; ++i) uf[i] = i;
    word* tmp = lT.data();
    int i = 0;
    while (i < L) {
      int j = i;
      const double t = late[i].second;
      while (j < L && late[j].second == t) ++j;
      for (int k = i; k < j; ++k) {
        const int y = late[k].first;
        l_fill(tmp, y, RB(y));
        bool att = l_count(tmp) > 0;
        if (!att) {
          l_fill(tmp, y, RK(y));
          for (int z = l_next(tmp, 0); z >= 0 && !att; z = l_next(tmp, z + 1))
            if (wt(y, lu[z]) <= t) att = true;
        }
        if (att) uunite(k, L);
        for (int r = 0; r < j; ++r)
          if (r != k && present_by(y, late[r].first, t)) uunite(k, r);
      }
      const int root = ufind(L);
      for (int k = 0; k < j; ++k)
        if (ufind(k) != root) return false;
      i = j;
    }
    return true;
  }
  // exact local fallback: the members of S re-indexed 0..m-1 for dismantle_core / connected_local / exact_betti
  bool l_exact_local(const word* S, int qs) {
    m = l_count(S);
    if (m == 0) return !(qs & 1);
    W = (m + 63) / 64;
    adj.assign((size_t)m * W, 0);
    act.assign(W, 0);
    int i = 0;
    for (int x = l_next(S, 0); x >= 0; x = l_next(S, x + 1), ++i) {
      setb(act.data(), i);
      const word* rx = l_row(x);
      word* ri = row(i);
      int pos = 0;
      for (int t = 0; t < lW; ++t) {
        if (!S[t]) continue;
        const word bits = pext64(rx[t], S[t]);
        if (bits) {
          ri[pos >> 6] |= bits << (pos & 63);
          if ((pos & 63) && (pos >> 6) + 1 < W) ri[(pos >> 6) + 1] |= bits >> (64 - (pos & 63));
        }
        pos += pc(S[t]);
      }
      ri[i >> 6] &= ~(word(1) << (i & 63));
    }
    budget -= (long long)m * m / 8;
    if (dismantle_core()) return true;
    for (int r = 0; r < m; ++r) {
      word* ri = row(r);
      for (int k = 0; k < W; ++k) ri[k] &= act[k];
    }
    if ((qs & 2) && !connected_local()) return false;
    if (qs & ~15) return false;
    if ((qs & 12) && het_integral) return false;  // Betti numbers over F2 do not exclude odd torsion
    if (qs & 12) {
      int b1 = 0, b2 = 0;
      if (!exact_betti((qs & 8) != 0, b1, b2)) return false;
      if ((qs & 4) && b1) return false;
      if ((qs & 8) && b2) return false;
    }
    return true;
  }
  bool l_connected_from(const word* S, int z0, int cnt, int depth) {
    word* reach = lb(depth, 0);
    word* rest = lb(depth, 3);
    const word* rz = l_row(z0);
    for (int t = 0; t < lW; ++t) { reach[t] = S[t] & rz[t]; rest[t] = S[t] & ~rz[t]; }
    rest[z0 >> 6] &= ~(word(1) << (z0 & 63));
    int restc = l_count(rest);
    reach[z0 >> 6] |= word(1) << (z0 & 63);
    budget -= 2 * (fhi - flo);
    if (!restc) return true;
    if (restc <= sweep_max || cnt <= sweep_cnt) {
      // (a sweep visits the members of rest in increasing order; a visit removes only the visited member)
      while (budget >= 0) {
        bool changed = false;
        for (int xv = l_next(rest, 0); xv >= 0; xv = l_next(rest, xv + 1)) {
          const int z = l_lowest_and(l_row(xv), reach);
          const int q = z < 0 ? fhi : l_wd(z);
          budget -= (q - flo + 1);
          if (q < fhi) {
            reach[xv >> 6] |= word(1) << (xv & 63);
            rest[xv >> 6] &= ~(word(1) << (xv & 63));
            changed = true;
            if (--restc == 0) return true;
          }
        }
        if (!changed) return false;
      }
      return false;
    }
    word* fail = lF.data();
    for (int t = 0; t < lW; ++t) fail[t] = 0;
    bool absorbed_since_fail = false;
    int k0 = flo;
    while (budget >= 0) {
      const int x = l_next_andnot(rest, fail, l_from_word(k0));
      if (x >= 0) k0 = l_wd(x);
      if (x < 0) {
        if (!restc) return true;
        if (!absorbed_since_fail) return false;
        for (int t = 0; t < lW; ++t) fail[t] = 0;
        absorbed_since_fail = false;
        k0 = flo;
        continue;
      }
      const int z = l_lowest_and(l_row(x), reach);
      budget -= (fhi - flo);
      if (z < 0) { fail[x >> 6] |= word(1) << (x & 63); continue; }
      const word* rzz = l_row(z);
      int got = 0;
      for (int t = 0; t < lW; ++t) {
        const word add = rest[t] & rzz[t];
        reach[t] |= add;
        rest[t] &= ~add;
        got += pc(add);
      }
      restc -= got;
      if (!restc) return true;
      budget -= (fhi - flo);
      absorbed_since_fail = true;
    }
    return false;
  }
  bool l_acyc(const word* S, int qs, int depth) {
    const int cnt = l_count(S);
    budget -= (fhi - flo);
    return l_acyc_c(S, cnt, qs, depth);
  }
  bool l_acyc_c(const word* S, int cnt, int qs, int depth) {
    if (cnt == 0) return !(qs & 1);
    qs &= ~1;
    if (!qs || cnt == 1) return true;
    auto in_s = [&](int g) -> int {  // local index of global g if it is in S, else -1
      const int i = l_idx(g);
      return (i >= 0 && l_in(S, i)) ? i : -1;
    };
    if (qs == 2) {
      int z = -1;
      if (hint[depth] >= 0) {
        const int* kn = knn + (size_t)hint[depth] * KNN;
        for (int i = 0; i < KNN && kn[i] >= 0; ++i) {
          const int c = in_s(kn[i]);
          if (c >= 0) { z = c; break; }
        }
      }
      if (z < 0)
        for (int c : central) {
          const int ci = in_s(c);
          if (ci >= 0) { z = ci; break; }
        }
      if (z < 0) z = l_next(S, 0);
      bool ok = l_connected_from(S, z, cnt, depth);
      if (!ok && budget >= 0 && cnt <= exact_limit(qs, depth)) ok = l_exact_local(S, qs);
      return ok;
    }
    int bestz = -1, bestcov = -1, tried = 0;
    const int hx = hint[depth];
    const int good = acc_div > 0 ? cnt - 1 - std::max(1, cnt / acc_div) : cnt;
    auto consider = [&](int z) {
      const word* rz = l_row(z);
      int cov = 0;
      for (int t = 0; t < lW; ++t) cov += pc(S[t] & rz[t]);
      budget -= (fhi - flo);
      ++tried;
      if (cov > bestcov) { bestcov = cov; bestz = z; }
    };
    if (hx >= 0) {
      const int* kn = knn + (size_t)hx * KNN;
      for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
        const int z = in_s(kn[i]);
        if (z >= 0) { ++got; consider(z); if (bestcov == cnt - 1) return true; }
      }
    }
    if (depth == 0 && pre_bz >= 0) {
      bestz = l_idx(pre_bz);
      bestcov = pre_bc;
      pre_bz = -1;
    } else if (bestcov < good)
      for (int zg : central) {
        const int z = in_s(zg);
        if (z >= 0) { consider(z); if (bestcov == cnt - 1) return true; if (bestcov >= good) break; }
        if (tried >= cmax + (hx >= 0 ? 2 : 0)) break;
      }
    if (bestcov < good) {
      // a few members spread over the word range: the first member, the first member of the first word at or after
      // the middle word, and the last member
      const int f = l_next(S, 0), l = l_last(S);
      if (f >= 0) {
        const int lo_w = l_wd(f), hi_w = l_wd(l), mid = (lo_w + hi_w) / 2;
        int pm = l_next(S, l_from_word(mid));
        const int picks[3] = {f, pm, l};
        for (int t = 0; t < npicks; ++t) {
          if (t && picks[t] == picks[t - 1]) continue;
          consider(picks[t]);
          if (bestcov == cnt - 1) return true;
          if (bestcov >= good) break;
        }
      }
    }
    if (bestcov == cnt - 1) return true;
    if (budget < 0) return false;
    bool ok;
    if (qs == 2) ok = l_connected_from(S, bestz, cnt, depth);
    else if (depth >= 7) ok = false;
    else {
      word* core = lb(depth, 1);
      word* N = lb(depth, 2);
      const word* rb = l_row(bestz);
      for (int t = 0; t < lW; ++t) core[t] = rb[t] & S[t];
      core[bestz >> 6] |= word(1) << (bestz & 63);
      int cc = bestcov + 1;
      const int sq = qs >> 1;
      ok = false;
      for (int pass = 0; pass < 3 && budget >= 0; ++pass) {
        bool progress = false;
        // the members of S outside core in increasing order (as v33's walk over the words: a visit can add only the
        // visited member to core)
        for (int x = l_next_andnot(S, core, 0); x >= 0 && budget >= 0; x = l_next_andnot(S, core, x + 1)) {
          const word* rx = l_row(x);
          int nc = 0;
          for (int t = 0; t < lW; ++t) { N[t] = rx[t] & core[t]; nc += pc(N[t]); }
          budget -= 2 * (fhi - flo);
          hint[depth + 1] = lu[x];
          if (l_acyc_c(N, nc, sq, depth + 1)) { core[x >> 6] |= word(1) << (x & 63); ++cc; progress = true; }
        }
        if (cc == cnt) { ok = true; break; }
        if (!progress) break;
      }
    }
    if (!ok && budget >= 0 && cnt <= exact_limit(qs, depth)) ok = l_exact_local(S, qs);
    return ok;
  }

  int static_check_l(int e, int& apex, int& cand2) {
    att_state = 0;
    const int a = eu[e], b = ev[e];
    const int h0 = ehint ? ehint[e] : -1;
    cur_hint = h0 >= 0 ? (h0 & ~HET_GEO) : -1;
    if (h0 >= 0 && (h0 & HET_GEO) && (qmask & ~3)) {  // v48: a geometric apex (as static_check)
      ++geo_hit;
      pre_bz = -1;
      cs_last = -1;
      fast_cone = true;
      cs_stored = false;
      apex = cur_hint;
      cand2 = cur_hint;
      return S_CONE;
    }
    pre_bz = -1;
    fast_cone = false;
    cs_stored = true;
    apex = -1;
    cand2 = -1;
    l_scan(a, b);
    const int cs = cs_last;
    // the fused test on the link's words (v34; always on): y0, the first nearest neighbour of a (else of b) in the link,
    // heads the candidate list of a link of at most pick_max members, so an apex y0 is the answer below; its coverage
    // is kept for the list when it is not one
    // v43: the hint heads the list of a big link too (l_pick_candidates), so it is tested here at any size (the
    // coverage is kept for that list when it is not an apex; HET_FUSED_HINT=0: v42, small links only)
    int y0 = -1, cov0 = -1;
    const bool hin = cs > 0 && cur_hint >= 0 && l_inwords(cur_hint);
    if (cs > 0 && (qmask & ~3) && (cs <= pick_max || (hin && fused_hint))) {
      if (hin) y0 = cur_hint;  // v42: the hint heads the list
      for (int side = 0; side < 2 && y0 < 0; ++side) {
        const int* kn = knn + (size_t)(side ? b : a) * KNN;
        for (int i = 0; i < KNN && kn[i] >= 0; ++i)
          if (l_inwords(kn[i])) { y0 = kn[i]; break; }
      }
      if (y0 >= 0) {
        const bool byh = hin && fused_hint;
        cov0 = l_cover(y0);
        if (byh) ++fh_try; else ++fz_try;
        if (cov0 == cs - 1) {
          if (byh) ++fh_hit; else ++fz_hit;
          cs_last = -1;  // (the members are not listed; certify_dyn_l makes the link if it needs it)
          fast_cone = true;
          cs_stored = false;
          apex = y0;
          cand2 = y0;
          return S_CONE;
        }
      }
    }
    l_members();
    if (cs == 0) return S_EMPTY;
    if (!(qmask & ~1)) return S_OK;
    if (!(qmask & ~3)) {
      int w = -1, scanned = 0;
      for (int x : ecc_order) {
        if (++scanned > 32) break;
        if (l_idx(x) >= 0) { w = x; break; }
      }
      if (w < 0) w = lu[0];
      return l_absorb_connected(w) ? S_OK : S_FAIL;
    }
    int best_w, best_cov;
    if (cs <= pick_max) {
      tmpi.clear();
      tmpc.clear();
      int bc = -1;
      if (cur_hint >= 0 && l_idx(cur_hint) >= 0) {  // v42: the hint first (y0 when it is in the link)
        const int cov = cur_hint == y0 ? cov0 : l_cover(cur_hint);
        tmpi.push_back(cur_hint);
        tmpc.push_back(cov);
        bc = cov;
        if (cov == cs - 1) {
          fast_cone = true;
          apex = cur_hint;
          cand2 = cur_hint;
          return S_CONE;
        }
      }
      for (int side = 0; side < 2; ++side) {
        const int* kn = knn + (size_t)(side ? b : a) * KNN;
        for (int i = 0, got = 0; i < KNN && kn[i] >= 0 && got < 2; ++i) {
          const int y = kn[i];
          if (l_idx(y) < 0) continue;
          ++got;
          const int cov = y == y0 ? cov0 : l_cover(y);
          tmpi.push_back(y);
          tmpc.push_back(cov);
          bc = std::max(bc, cov);
          if (cov == cs - 1) {
            fast_cone = true;
            apex = y;
            cand2 = tmpi[0];
            return S_CONE;
          }
        }
      }
      l_pick_rest(a, b, cs, bc);
    } else {
      l_pick_candidates(a, b, cs);
      if (y0 >= 0 && cov0 >= 0 && !tmpi.empty() && tmpi[0] == y0) tmpc[0] = cov0;  // (v43: the hint's, known)
    }
    const int ap = l_static_apex(best_w, best_cov, cs);
    if (!tmpi.empty()) cand2 = tmpi[0];
    if (ap >= 0) { apex = ap; return S_CONE; }
    apex = best_w;
    if (adaptive && give_up()) { att_state = 2; return S_UNKNOWN; }
    att_state = 1;
    ++oac_try;
    central.assign(tmpi.begin(), tmpi.end());
    if (best_w >= 0) central.insert(central.begin(), best_w);
    flo = l_wd(0);
    fhi = l_wd(cs - 1) + 1;
    budget = 400000;
    hint[0] = -1;
    pre_bz = best_w;
    pre_bc = best_cov;
    word* S = lS.data();
    l_full(S);
    if (l_acyc(S, qmask, 0)) { ++oac_ok; return S_OK; }
    return budget < 0 ? S_UNKNOWN : S_FAIL;
  }

  int l_oac_events(double s) {
    late_fill();
    // The caller already checked Kany when there are no late joiners.
    // the dynamic universe F = Cs + late joiners (disjoint: a joiner has a kept edge to a or b)
    lcs.assign(lu.begin(), lu.begin() + lm);
    {
      vector<int>& L = lL;
      L.clear();
      for (auto& J : late) L.push_back(J.first);
      std::sort(L.begin(), L.end());
      if (lu.size() < lcs.size() + L.size()) lu.resize(lcs.size() + L.size());
      std::merge(lcs.begin(), lcs.end(), L.begin(), L.end(), lu.begin());
      l_universe((int)(lcs.size() + L.size()));
    }
    if (!lm) return 1;
    flo = l_wd(0);
    fhi = l_wd(lm - 1) + 1;
    budget = 400000;
    ++tst;
    for (auto& J : late) { tstamp[J.first] = tst; tjoin[J.first] = J.second; }
    auto tj = [&](int x) { return tstamp[x] == tst ? tjoin[x] : s; };
    double horizon = INF;
    {
      int tried = 0;
      for (int w : central) {
        if (tried >= 3) break;
        const int iw = w >= 0 ? l_idx(w) : -1;
        if (iw < 0) continue;
        ++tried;
        double T0 = tj(w);
        bool ok = true;
        const word* rb = l_row(iw);
        const word* rk = l_krow(iw);
        for (int i = 0; i < lm && ok; ++i) {
          if (i == iw) continue;
          const int y = lu[i];
          double tw;
          if (l_in(rb, i)) tw = s;
          else if (l_in(rk, i)) tw = wt(w, y);
          else { ok = false; break; }
          T0 = std::max(T0, std::max(tj(y), tw));
          if (T0 >= horizon) { ok = false; break; }
        }
        if (ok) horizon = std::min(horizon, T0);
      }
    }
    evs.clear();
    for (auto& J : late)
      if (J.second < horizon) evs.push_back({J.second, J.first, -1});
    // (v49: the members d > c lie in the universe words from c's on: only that part of c's KB row is made, in a scratch
    // row, unless the whole row is made already)
    word* kup = lF.data();
    for (int ic = 0, qc = 0; ic < lm; ++ic) {  // kept edges cd (value > s, below the horizon) inside F, d > c
      const int c = lu[ic];
      while (qc + 1 < lnw && lwb[qc + 1] <= ic) ++qc;
      if (!tb(Kanyd, c)) continue;
      const word* kc;
      if (lflag[ic] & 2) kc = l_krow(ic);
      else { l_fill(kup, c, RK(c), qc); kc = kup; }
      for (int id = l_next(kc, ic + 1); id >= 0; id = l_next(kc, id + 1)) {
        lpairs.push_back({ic, id});
        if (!dense_wt) {  // (v49: the values are read after the loop; their rows' entries are requested now)
          __builtin_prefetch(&rp[c]);
          __builtin_prefetch(&rp[c + 1]);
        }
      }
    }
    // v49: the kept edges' values, the row entries prefetched first (one miss after another was 12% of the R^10 cloud's
    // trimming); the same events in the same order as before
    if (!dense_wt)
      for (auto& P : lpairs) {
        const int c = lu[P.first];
        const int b0 = rp[c], len = rp[c + 1] - b0;
        __builtin_prefetch(rc + b0 + (len >> 1));
        __builtin_prefetch(rc + b0 + (len >> 2));
        __builtin_prefetch(rc + b0 + ((3 * len) >> 2));
      }
    for (auto& P : lpairs) {
      const int ic = P.first, id = P.second, c = lu[ic], d = lu[id];
      const double wv = wt(c, d);
      if (!(wv < horizon)) continue;
      lflag[ic] |= 4;
      lflag[id] |= 4;
      if (wv > std::max(tj(c), tj(d))) evs.push_back({wv, c, d});
    }
    lpairs.clear();
    if (evs.empty()) return 1;
    if ((long long)evs.size() > 200000) return -1;
    std::sort(evs.begin(), evs.end(), [](const Ev& x, const Ev& y) {
      if (x.t != y.t) return x.t < y.t;
      return x.y < y.y;  // vertex joins first
    });
    word* Kc = lKc.data();
    for (int t = 0; t < lW; ++t) Kc[t] = 0;
    for (int g : lcs) { const int i = l_idx(g); Kc[i >> 6] |= word(1) << (i & 63); }
    word* tS = lT.data();
    const bool cum = cumulative();
    auto setov = [&](int ix, int iy) {
      l_row(ix)[iy >> 6] |= word(1) << (iy & 63);
      l_row(iy)[ix >> 6] |= word(1) << (ix & 63);
    };
    auto apply = [&](const Ev& E, bool check) -> bool {
      bool ok = true;
      if (E.y < 0) {
        const int y = E.x, iy = l_idx(y);
        if (lflag[iy] & 4) {  // kept edges yz with z already in the link, value <= join time
          const word* ky = l_krow(iy);
          for (int t = 0; t < lW; ++t) tS[t] = ky[t] & Kc[t];
          for (int iz = l_next(tS, 0); iz >= 0; iz = l_next(tS, iz + 1))
            if (wt(y, lu[iz]) <= E.t) setov(iy, iz);
        }
        if (check) {
          bool empty = true;
          for (int t = 0; t < lW && empty; ++t) empty = (Kc[t] == 0);
          if (!empty) {
            const word* ry = l_row(iy);
            for (int t = 0; t < lW; ++t) tS[t] = ry[t] & Kc[t];
            hint[1] = y;
            ok = l_acyc(tS, qmask >> 1, 1);
          }
        }
        Kc[iy >> 6] |= word(1) << (iy & 63);
      } else {
        const int ic = l_idx(E.x), id = l_idx(E.y);
        if (check) {
          const word* rc_ = l_row(ic);
          const word* rd_ = l_row(id);
          for (int t = 0; t < lW; ++t) tS[t] = rc_[t] & rd_[t] & Kc[t];
          hint[1] = E.x;
          ok = l_acyc(tS, qmask >> 2, 1);
        }
        setov(ic, id);
      }
      return ok;
    };
    size_t i = 0;
    while (i < evs.size()) {
      size_t j = i + 1;
      while (j < evs.size() && evs[j].t == evs[i].t) ++j;
      bool ok = true;
      if (j == i + 1) {
        ok = apply(evs[i], true);
        if (!ok && !cum && budget >= 0) { hint[0] = -1; ok = l_acyc(Kc, qmask, 0); }
      } else {
        for (size_t k = i; k < j; ++k) apply(evs[k], false);
        hint[0] = -1;
        ok = l_acyc(Kc, qmask, 0);
      }
      if (!ok) return budget < 0 ? -1 : 0;
      i = j;
    }
    return 1;
  }

  // v34: prefetches for an edge a few iterations ahead (its place in the order is known): the endpoints' index entries
  // (stage 1), then the words of both rows that the link reads (stage 2; P: a payload array, B or KB)
  inline void pf_index(int x) const {
    __builtin_prefetch(&vlo[x]);
    __builtin_prefetch(&vhi[x]);
    __builtin_prefetch(knn + (size_t)x * KNN);
    if constexpr (PK) {
      __builtin_prefetch(&pb[x]);
      __builtin_prefetch(&coff[x]);
      __builtin_prefetch(&c0[x]);
    } else {
      __builtin_prefetch(&rb0[x]);
    }
  }
  // v42: an edge's hint: its entry (12 places ahead), its index entries (8), the words of its row the link reads (4)
  inline void pf_hint_entry(int e) const { if (ehint) __builtin_prefetch(ehint + e); }
  inline void pf_hint_index(int e) const {
    if (!ehint) return;
    const int h = ehint[e];
    if (h >= 0 && !(h & HET_GEO)) pf_index(h);  // (v48: a geometric apex's rows are not read)
  }
  inline void pf_hint_row(int e, int a, int b, const word* P) const {
    if (!ehint) return;
    const int h = ehint[e];
    if (h < 0 || (h & HET_GEO)) return;
    if constexpr (PK) {
      __builtin_prefetch(&cmask[coff[h]]);
      __builtin_prefetch(&crank[coff[h]]);
      for (long long p = pb[h], q = pb[h + 1]; p < q; p += 8) __builtin_prefetch(P + p);
    } else {
      const int lo = std::max(std::max(vlo[a], vlo[b]), vlo[h]), hi = std::min(std::min(vhi[a], vhi[b]), vhi[h]);
      for (int k = lo; k < hi; k += 8) __builtin_prefetch(P + rb0[h] + k);
    }
  }
  // v47: the two words an edge's removal (or its move to KB) changes in a payload array P: (a, b >> 6) and (b, a >> 6),
  // with intent to write.  Packed rows: the chunk entries first (stage 1), then the words (stage 2).
  inline void pf_drop1(int a, int b) const {
    if constexpr (PK) {
      for (int t = 0; t < 2; ++t) {
        const int x = t ? b : a, y = t ? a : b;
        const long long en = coff[x] + (((y >> 6) >> 6) - c0[x]);
        __builtin_prefetch(&cmask[en]);
        __builtin_prefetch(&crank[en]);
      }
    } else {
      (void)a;
      (void)b;
    }
  }
  inline void pf_drop2(int a, int b, const word* P) const {
    __builtin_prefetch(P + word_idx(a, b >> 6), 1);
    __builtin_prefetch(P + word_idx(b, a >> 6), 1);
  }
  inline void pf_rows(int a, int b, const word* P) const {
    if constexpr (PK) {
      for (int x : {a, b}) {
        __builtin_prefetch(&cmask[coff[x]]);
        __builtin_prefetch(&crank[coff[x]]);
        for (long long p = pb[x], q = pb[x + 1]; p < q; p += 8) __builtin_prefetch(P + p);
      }
    } else {
      const int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      for (int x : {a, b})
        for (int k = lo; k < hi; k += 8) __builtin_prefetch(P + rb0[x] + k);
    }
  }
  bool certify_dyn_l(int e, int code, int apex, int cand2, bool recompute) {
    const int a = eu[e], b = ev[e];
    const double s = ew[e];
    bool have_late = false, cone_failed = false;
    if (recompute) {
      code = static_check_l(e, apex, cand2);
      if (code == S_CONE && !cs_stored) {
        int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
        if (hi < lo) hi = lo;
        collect_late(a, b, lo, hi);
        have_late = true;
        bool ok = true;
        for (size_t i = 0; i < late.size(); ++i)
          if (!apex_ok(apex, i)) { ok = false; break; }
        if (ok) { ++st[3]; return true; }
        cone_failed = true;
        l_link(a, b);
      }
    } else if (v45_short && (code == S_FAIL || code == S_UNKNOWN) && (qmask & ~3)) {  // (v45: as certify_dyn)
      ++st[code == S_FAIL ? 7 : 6];
      return false;
    } else if (v45_short && code == S_EMPTY && need(-1)) {
      int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi < lo) hi = lo;
      collect_late(a, b, lo, hi, true);
      ++st[late.empty() ? 2 : 7];
      return false;
    } else if (code == S_CONE) {
      int lo = std::max(vlo[a], vlo[b]), hi = std::min(vhi[a], vhi[b]);
      if (hi < lo) hi = lo;
      collect_late(a, b, lo, hi, true);
      have_late = true;
      bool ok = true;
      for (size_t i = 0; i < late.size(); ++i)
        if (!apex_ok(apex, i)) { ok = false; break; }
      if (ok) { ++st[3]; return true; }
      cone_failed = true;
      l_link(a, b);
    } else l_link(a, b);
    const int cs = cs_last;
    if (v45_short && (code == S_FAIL || code == S_UNKNOWN) && (qmask & ~3)) { ++st[code == S_FAIL ? 7 : 6]; return false; }  // (v45)
    if (!have_late) collect_late(a, b, rlo, rhi);
    const int m_total = cs + (int)late.size();
    if (m_total == 0) { ++st[2]; return !need(-1); }
    if (cs == 0 && need(-1)) { ++st[7]; return false; }
    if (!(qmask & ~1)) return true;
    if (!(qmask & ~3)) {
      if (code != S_OK) { ++st[7]; return false; }
      if (l_late_connected_p1()) { ++st[4]; return true; }
      ++st[7];
      return false;
    }
    if (code == S_FAIL) { ++st[7]; return false; }
    if (code == S_UNKNOWN) { ++st[6]; return false; }
    if (code == S_CONE && !cone_failed) {
      bool ok = true;
      for (size_t i = 0; i < late.size(); ++i)
        if (!apex_ok(apex, i)) { ok = false; break; }
      if (ok) { ++st[3]; return true; }
    }
    if (late.empty()) {
      int c2 = 0;
      for (int i = 0; i < lm && c2 < 2; ++i) c2 += tb(Kanyd, lu[i]);
      if (c2 < 2) { ++st[5]; return true; }
    }
    central.clear();
    if (cs > 0) {  // v44: as certify_dyn
      if (cand2 >= 0) central.push_back(cand2);
      if (apex >= 0) central.insert(central.begin(), apex);
    }
    const int res = l_oac_events(s);
    if (res > 0) { ++st[5]; return true; }
    if (res < 0) ++st[6];
    else ++st[7];
    return false;
  }
};

template <bool PK>
inline bool Ctx<PK>::give_up() {
  if (adapt_shared) return adapt_shared->give_up(cur_pos);
  return oac_try > adapt_tries && oac_ok * adapt_ratio < oac_try;
}

}  // namespace


template <class T> struct TypeTag { using type = T; };

static int het_trim_impl(int n, int M, const int* u, const int* v, const double* w, int qmask,
                         const int* limits, int threads, uint8_t* keep_out, long long* stats_out, const uint8_t* fixed,
                         const int* hint, const std::function<void()>* inputs_read = nullptr) {
  const bool hprof = !t_quiet && std::getenv("HET_PROF") != nullptr;
  // v41 (measurements): HET_CYC_DUMP=file: the cycles of every edge's certificate in the sequential pass (one thread;
  // uint64 per input edge, 0 for an edge not certified there), written after the main loop
  const char* cyc_path = t_quiet ? nullptr : std::getenv("HET_CYC_DUMP");
  vector<unsigned long long> cycd;
  if (cyc_path) cycd.assign((size_t)M, 0);
  const double T0 = het_now();
  CtxPre cp;  // (v32: the context of the chosen row layout is made after the choice, from this)
  cp.n = n;
  cp.M = M;
  cp.qmask = qmask;
  cp.fixed = fixed;
  if (const char* hl = std::getenv("HET_LOCAL")) cp.local_cfg = hl[0] != '0' ? 1 : 0;
  if (const char* hp = std::getenv("HET_PREFETCH")) cp.prefetch = hp[0] != '0';
  if (const char* hf = std::getenv("HET_FUSED_HINT")) cp.fused_hint = hf[0] != '0';
  if (const char* ha = std::getenv("HET_ADAPT")) {
    long long t = 4000, r = 30;
    if (std::sscanf(ha, "%lld,%lld", &t, &r) == 2 && t >= 0 && r > 0) { cp.adapt_tries = t; cp.adapt_ratio = r; }
  }
  cp.GW = (n + 63) / 64;
  if (limits) {
    if (limits[0] > 0) cp.max_link = limits[0];
    if (limits[0] < 0) { cp.max_link = -limits[0]; cp.adaptive = false; cp.exact_small_top = cp.max_link; cp.exact_small_sub = cp.max_link; }
    if (limits[1] > 0) cp.max_events = limits[1];
    if (limits[2] > 0) cp.max_cycle = limits[2];
    if (limits[3] > 0) cp.max_tri = limits[3];
  }
  // v44: the setup on ST threads.  Every parallel part splits the edges into slices or the vertices into ranges and
  // keeps every order of the one-thread setup (the radix sort's scatter goes by digit, then slice: stable; a vertex's
  // entries are written by the thread of its range, in edge order), so the arrays are the same for any number of
  // threads.  One thread below 2^18 edges; HET_SETUP_SERIAL=1 forces one (tests).
  int ST = threads < 0 ? -threads : threads;
  if (ST == 0) ST = std::max(1, (int)std::thread::hardware_concurrency());
  ST = std::max(1, std::min(ST, 16));
  if (M < (1 << 18) || std::getenv("HET_SETUP_SERIAL")) ST = 1;
  auto slice = [&](int t, long long N, long long& a0, long long& a1) { a0 = N * t / ST; a1 = N * (t + 1) / ST; };
  // vertex ranges of the ST threads: by the prefix counts offs (n + 1 entries), or by number
  auto vranges = [&](const int* offs) {
    vector<int> vr(ST + 1, n);
    vr[0] = 0;
    for (int t = 1; t < ST; ++t) {
      const int x = offs ? (int)(std::lower_bound(offs, offs + n + 1, (int)((long long)offs[n] * t / ST)) - offs)
                         : (int)((long long)n * t / ST);
      vr[t] = std::min(n, std::max(vr[t - 1], x));
    }
    return vr;
  };
  uvector<int> uu(M), vv(M);
  het_par(ST, [&](int t) {
    long long e0, e1;
    slice(t, M, e0, e1);
    for (long long e = e0; e < e1; ++e) { uu[e] = std::min(u[e], v[e]); vv[e] = std::max(u[e], v[e]); }
  });
  // out[x] += the number of edge ends at x (out: n entries)
  auto count_ends = [&](int* out) {
    if (ST == 1) {
      for (int e = 0; e < M; ++e) { ++out[uu[e]]; ++out[vv[e]]; }
      return;
    }
    vector<vector<int>> part(ST - 1, vector<int>(n, 0));
    het_par(ST, [&](int t) {
      int* c1 = t ? part[t - 1].data() : out;
      long long e0, e1;
      slice(t, M, e0, e1);
      for (long long e = e0; e < e1; ++e) { ++c1[uu[e]]; ++c1[vv[e]]; }
    });
    het_par(ST, [&](int t) {
      long long x0, x1;
      slice(t, n, x0, x1);
      for (int q = 0; q < ST - 1; ++q) {
        const int* pq = part[q].data();
        for (long long x = x0; x < x1; ++x) out[x] += pq[x];
      }
    });
  };
  // tie order of equal values: original labels (as the reference).  (v34: computed when needed, no array)
  auto pk0 = [&](int e) -> long long { return (long long)uu[e] * n + vv[e]; };
  // edges in decreasing order of value, ties in decreasing (u, v) of the input labels: a stable sort of the
  // edges listed in increasing (u, v) by increasing value, read backwards.  v26: LSD radix with 11-bit
  // digits on the top 33 significant bits of key - min key (at most 3 passes, histograms in L1), then the
  // runs of equal digits stably by the full key (v25: four 16-bit passes).  Same order as before.
  uvector<int> order(M);
  // v35 (out-of-order pass): bit i set when position i starts a new value group by the sequential pass's rule
  // (w < the value of the current group, which starts at +inf); kept edges of a group are moved to KB when it ends
  vector<uint64_t> gbits;
  {
    uvector<uint64_t> key(M), key2(M);
    uvector<int> o2(M);
    vector<char> unsorted(ST, 0);
    het_par(ST, [&](int t) {
      long long e0, e1;
      slice(t, M, e0, e1);
      bool un = false;
      for (long long e = e0; e < e1; ++e) {
        if (e && pk0((int)e) < pk0((int)e - 1)) un = true;
        order[e] = (int)e;
      }
      unsorted[t] = un;
    });
    bool sorted_uv = true;
    for (int t = 0; t < ST; ++t) if (unsorted[t]) sorted_uv = false;
    if (!sorted_uv) std::sort(order.begin(), order.end(), [&](int x, int y) { return pk0(x) < pk0(y); });
    vector<uint64_t> kmn(ST, ~uint64_t(0)), kmx(ST, 0);
    het_par(ST, [&](int t) {
      long long i0, i1;
      slice(t, M, i0, i1);
      uint64_t mn = ~uint64_t(0), mx = 0;
      for (long long i = i0; i < i1; ++i) {
        double x = w[order[i]];
        uint64_t b;
        std::memcpy(&b, &x, 8);
        key[i] = (b >> 63) ? ~b : (b | (uint64_t(1) << 63));
        mn = std::min(mn, key[i]);
        mx = std::max(mx, key[i]);
      }
      kmn[t] = mn;
      kmx[t] = mx;
    });
    uint64_t kmin = ~uint64_t(0), kmax = 0;
    for (int t = 0; t < ST; ++t) { kmin = std::min(kmin, kmn[t]); kmax = std::max(kmax, kmx[t]); }
    const uint64_t dr = M ? kmax - kmin : 0;
    const int bl = dr ? 64 - __builtin_clzll(dr) : 0;
    const int gb = std::min(bl, 33), sh0 = bl - gb;
    auto gk = [&](uint64_t k) -> uint64_t { return (k - kmin) >> sh0; };
    vector<int> pcnt((size_t)ST * 2048);  // (v44: a histogram per slice; the slices' places by digit, then slice)
    for (int sh = 0; sh < gb; sh += 11) {
      const int nb = 1 << std::min(11, gb - sh);
      const uint64_t msk = (uint64_t)nb - 1;
      het_par(ST, [&](int t) {
        int* cn = &pcnt[(size_t)t * 2048];
        std::memset(cn, 0, (size_t)nb * sizeof(int));
        long long i0, i1;
        slice(t, M, i0, i1);
        for (long long i = i0; i < i1; ++i) ++cn[(gk(key[i]) >> sh) & msk];
      });
      int acc = 0;
      for (int d = 0; d < nb; ++d)
        for (int t = 0; t < ST; ++t) {
          int& c1 = pcnt[(size_t)t * 2048 + d];
          const int x = c1;
          c1 = acc;
          acc += x;
        }
      het_par(ST, [&](int t) {
        int* cn = &pcnt[(size_t)t * 2048];
        long long i0, i1;
        slice(t, M, i0, i1);
        for (long long i = i0; i < i1; ++i) {
          const int pos = cn[(gk(key[i]) >> sh) & msk]++;
          key2[pos] = key[i];
          o2[pos] = order[i];
        }
      });
      key.swap(key2);
      order.swap(o2);
    }
    if (sh0 > 0) {  // digits equal, low bits may differ: order such runs by the full key (stable)
      vector<std::pair<uint64_t, int>> run;
      for (int i = 0; i < M;) {
        int j = i + 1;
        while (j < M && gk(key[j]) == gk(key[i])) ++j;
        bool mixed = false;
        for (int t = i + 1; t < j && !mixed; ++t) mixed = key[t] != key[i];
        if (mixed) {
          run.clear();
          for (int t = i; t < j; ++t) run.push_back({key[t], order[t]});
          std::stable_sort(run.begin(), run.end(), [](const std::pair<uint64_t, int>& x, const std::pair<uint64_t, int>& y) { return x.first < y.first; });
          for (int t = i; t < j; ++t) { key[t] = run[t - i].first; order[t] = run[t - i].second; }
        }
        i = j;
      }
    }
    std::reverse(order.begin(), order.end());
    if (threads != 1 && M > 0) {
      gbits.assign(((size_t)M + 63) / 64, 0);
      double cur = INF;
      for (int i = 0; i < M; ++i) {
        const uint64_t k = key[(size_t)M - 1 - i];
        const uint64_t b = (k >> 63) ? (k ^ (uint64_t(1) << 63)) : ~k;
        double x;
        std::memcpy(&x, &b, 8);
        if (x < cur) { cur = x; gbits[(size_t)i >> 6] |= uint64_t(1) << (i & 63); }
      }
    }
  }
  // locality-preserving relabelling (reverse Cuthill-McKee) for sparse graphs: neighbourhoods
  // then occupy few bitset words and every certificate works on that range only
#ifdef HET_STATS
  const bool no_rcm = std::getenv("HET_NO_RCM") != nullptr;  // (review: keep the caller's order)
#else
  const bool no_rcm = false;
#endif
  vector<int> relab;  // (v42: the RCM labels, for the hints)
  if (!no_rcm && ((double)M < 0.125 * (double)n * (n - 1) / 2.0 || std::getenv("HET_FORCE_RCM"))) {
    vector<int> dg(n, 0), off(n + 1, 0);
    uvector<int> adjl(2 * (size_t)M);
    count_ends(dg.data());
    for (int i = 0; i < n; ++i) off[i + 1] = off[i] + dg[i];
    vector<int> pos(off.begin(), off.end() - 1);
    {  // (v44: by vertex ranges, every thread through all edges in order)
      const vector<int> vr = vranges(off.data());
      het_par(ST, [&](int t) {
        const int x0 = vr[t], x1 = vr[t + 1];
        for (int e = 0; e < M; ++e) {
          const int a = uu[e], b = vv[e];
          if (a >= x0 && a < x1) adjl[pos[a]++] = b;
          if (b >= x0 && b < x1) adjl[pos[b]++] = a;
        }
      });
    }
    vector<int> byd(n);
    for (int i = 0; i < n; ++i) byd[i] = i;
    std::sort(byd.begin(), byd.end(), [&](int x, int y) { return dg[x] < dg[y] || (dg[x] == dg[y] && x < y); });
    vector<int> ord, level(n, -1), q;
    ord.reserve(n);
    vector<char> seen(n, 0);
    auto bfs_last = [&](int s0) {  // a minimum-degree vertex of the last BFS level from s0
      q.assign(1, s0);
      level[s0] = 0;
      size_t h = 0;
      int best = s0;
      while (h < q.size()) {
        int x = q[h++];
        for (int t = off[x]; t < off[x + 1]; ++t) {
          int y = adjl[t];
          if (level[y] < 0) { level[y] = level[x] + 1; q.push_back(y); }
        }
      }
      int L = level[q.back()];
      for (int x : q) if (level[x] == L && dg[x] < dg[best]) best = x;
      if (level[best] != L) best = q.back();
      for (int x : q) level[x] = -1;
      return best;
    };
    vector<int> nb;
    for (int s0 : byd) {
      if (seen[s0]) continue;
      int st0 = bfs_last(s0);
      size_t h = ord.size();
      ord.push_back(st0);
      seen[st0] = 1;
      while (h < ord.size()) {
        int x = ord[h++];
        nb.clear();
        for (int t = off[x]; t < off[x + 1]; ++t)
          if (!seen[adjl[t]]) { seen[adjl[t]] = 1; nb.push_back(adjl[t]); }
        std::sort(nb.begin(), nb.end(), [&](int p1, int p2) { return dg[p1] < dg[p2] || (dg[p1] == dg[p2] && p1 < p2); });
        for (int y : nb) ord.push_back(y);
      }
    }
    std::reverse(ord.begin(), ord.end());
    vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[ord[i]] = i;
    het_par(ST, [&](int t) {
      long long e0, e1;
      slice(t, M, e0, e1);
      for (long long e = e0; e < e1; ++e) {
        const int a = perm[uu[e]], b = perm[vv[e]];
        uu[e] = std::min(a, b);
        vv[e] = std::max(a, b);
      }
    });
    if (hint) relab.swap(perm);
  }
  const double T1 = het_now();
  if (hprof) het_mem_print("after sort, relabel:");
  cp.eu = uu.data();
  cp.ev = vv.data();
  cp.ew = w;
  vector<int> ehint_store;  // v42
  const bool geo_ok = !(std::getenv("HET_GEO") && std::getenv("HET_GEO")[0] == '0');  // (v48: HET_GEO=0 ignores the bit)
  if (hint && !std::getenv("HET_NO_HINTS")) {
    ehint_store.resize((size_t)M);
    het_par(ST, [&](int t) {
      long long e0, e1;
      slice(t, M, e0, e1);
      long long ng = 0;
      for (long long e = e0; e < e1; ++e) {
        int h = hint[e];
        const int g = (h >= 0 && geo_ok) ? (h & HET_GEO) : 0;  // v48: the geometric bit stays with the relabelled apex
        if (h >= 0) h &= ~HET_GEO;
        if (h < 0 || h >= n) h = -1;
        else if (!relab.empty()) h = relab[h];
        ehint_store[e] = h >= 0 ? (h | g) : -1;
        ng += h >= 0 && g;
      }
      g_geo_flag.fetch_add(ng, std::memory_order_relaxed);
    });
    cp.ehint = ehint_store.data();
  }
  // v46: u, v and hint are not read again (w and fixed are): the caller may release them (a large cell's subproblem)
  if (inputs_read && *inputs_read) (*inputs_read)();
  const bool dense_graph = (double)M >= 0.125 * (double)n * (n - 1) / 2.0;
  // (v29: the n x n value matrix only up to n = 8192 (512 MB); larger dense graphs use the sorted rows)
  const bool dense_mat = dense_graph && n <= 8192;
  vector<double> Wt_store;
  vector<int> rp_store;
  // v44: with sorted rows (no n x n matrix): every vertex's degree, largest value and nearest neighbours, made from its
  // row while the row is still in edge order (the order of the one-thread loop over the edges)
  constexpr int KNN0 = 6;
  vector<int> deg_pre, knn_pre;
  vector<double> maxv_pre;
  uvector<int> rc_store;
  uvector<double> rv_store;
  if (dense_mat) {
    Wt_store.assign((size_t)n * n, INF);
    cp.Wt = Wt_store.data();
  } else {
    rp_store.assign(n + 1, 0);
    count_ends(rp_store.data() + 1);
    for (int i = 0; i < n; ++i) rp_store[i + 1] += rp_store[i];
    // rows sorted by neighbour.  v34: every row is filled in edge order and then sorted on its own (stably: a
    // repeated edge keeps its input order, as before), in parallel; v26 grouped all directed entries by neighbour
    // in temporary arrays first (12 bytes per entry: 1 GB at 10^6 points)
    rc_store.resize(2 * (size_t)M);
    rv_store.resize(2 * (size_t)M);
    {  // (v44: by vertex ranges, every thread through all edges in order)
      vector<int> fillp(rp_store.begin(), rp_store.end() - 1);
      const vector<int> vr = vranges(rp_store.data());
      het_par(ST, [&](int t) {
        const int x0 = vr[t], x1 = vr[t + 1];
        for (int e = 0; e < M; ++e) {
          const int a = uu[e], b = vv[e];
          if (a >= x0 && a < x1) { const int k = fillp[a]++; rc_store[k] = b; rv_store[k] = w[e]; }
          if (b >= x0 && b < x1) { const int k = fillp[b]++; rc_store[k] = a; rv_store[k] = w[e]; }
        }
      });
      // v44: the rows are in edge order here: degrees, largest values, nearest neighbours as the loop over the edges
      // made them (the same insertion order, so the same ties)
      deg_pre.assign(n, 0);
      maxv_pre.assign(n, -INF);
      knn_pre.assign((size_t)n * KNN0, -1);
      het_par(ST, [&](int t) {
        for (int x = vr[t]; x < vr[t + 1]; ++x) {
          double Wk[KNN0];
          for (int q = 0; q < KNN0; ++q) Wk[q] = INF;
          int* Ik = &knn_pre[(size_t)x * KNN0];
          double mx = -INF;
          for (int k = rp_store[x]; k < rp_store[x + 1]; ++k) {
            const double wv = rv_store[k];
            mx = std::max(mx, wv);
            if (!(wv < Wk[KNN0 - 1])) continue;
            int q = KNN0 - 1;
            while (q > 0 && Wk[q - 1] > wv) { Wk[q] = Wk[q - 1]; Ik[q] = Ik[q - 1]; --q; }
            Wk[q] = wv;
            Ik[q] = rc_store[k];
          }
          deg_pre[x] = rp_store[x + 1] - rp_store[x];
          maxv_pre[x] = mx;
        }
      });
    }
    // up to 32 MB of temporaries (M <= 1.4 million): the rows sorted by a second fill (the graph is symmetric: going
    // through the rows y = 0, 1, ... and appending y to the row of every entry x of row y lists each row's neighbours
    // in increasing order, repeated edges in input order; the sorts below made small inputs 3-11% slower than v33);
    // larger graphs sort every row on its own, in parallel, without the second copy
    if (2 * (size_t)M * (sizeof(int) + sizeof(double)) <= ((size_t)32 << 20)) {
      uvector<int> rc2(2 * (size_t)M);
      uvector<double> rv2(2 * (size_t)M);
      vector<int> fillp(rp_store.begin(), rp_store.end() - 1);
      for (int y = 0; y < n; ++y)
        for (int k = rp_store[y]; k < rp_store[y + 1]; ++k) {
          const int q = fillp[rc_store[k]]++;
          rc2[q] = y;
          rv2[q] = rv_store[k];
        }
      rc_store.swap(rc2);
      rv_store.swap(rv2);
    } else {
      const int tc = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency());
      const int TS = M >= (1 << 20) ? std::max(1, std::min(tc, 4)) : 1;
      int nbits = 1;  // (v44: labels below 2^nbits; a row of at most 2^(32 - nbits) entries sorts 32-bit keys, the same order)
      while (nbits < 31 && ((long long)1 << nbits) < n) ++nbits;
      const int lb = 32 - nbits;
      auto sort_rows = [&](int t) {
        const long long tot = 2 * (long long)M, a = tot * t / TS, b2 = tot * (t + 1) / TS;
        vector<uint64_t> key;
        vector<uint32_t> key32, rk, rk2, ri, ri2;
        vector<double> val;
        // the rows whose first entry lies in [a, b2)
        int x = (int)(std::upper_bound(rp_store.begin(), rp_store.end(), (int)a) - rp_store.begin()) - 1;
        if (t == 0) x = 0;
        for (; x < n && rp_store[x] < b2; ++x) {
          if (t > 0 && rp_store[x] < a) continue;
          const int b = rp_store[x], e = rp_store[x + 1], L = e - b;
          bool sorted = true;
          for (int k = b + 1; k < e && sorted; ++k) sorted = rc_store[k - 1] <= rc_store[k];
          if (sorted) continue;
          val.assign(rv_store.begin() + b, rv_store.begin() + e);
          if (L >= 128) {  // v44: a long row by bytes of (column - its smallest), LSD and stable: the same order
            int mn = rc_store[b], mx = rc_store[b];
            for (int k = b + 1; k < e; ++k) { mn = std::min(mn, rc_store[k]); mx = std::max(mx, rc_store[k]); }
            const uint32_t span = (uint32_t)(mx - mn);
            int passes = 1;
            while (passes < 4 && (span >> (8 * passes)) != 0) ++passes;
            rk.resize(L); rk2.resize(L); ri.resize(L); ri2.resize(L);
            for (int k = 0; k < L; ++k) { rk[k] = (uint32_t)(rc_store[b + k] - mn); ri[k] = (uint32_t)k; }
            for (int ps = 0; ps < passes; ++ps) {
              uint32_t cnt[257] = {0};
              const int sh = 8 * ps;
              for (int k = 0; k < L; ++k) ++cnt[((rk[k] >> sh) & 255) + 1];
              for (int q = 0; q < 256; ++q) cnt[q + 1] += cnt[q];
              for (int k = 0; k < L; ++k) {
                const uint32_t pos = cnt[(rk[k] >> sh) & 255]++;
                rk2[pos] = rk[k];
                ri2[pos] = ri[k];
              }
              rk.swap(rk2);
              ri.swap(ri2);
            }
            for (int k = 0; k < L; ++k) { rc_store[b + k] = (int)rk[k] + mn; rv_store[b + k] = val[ri[k]]; }
            continue;
          }
          if ((long long)L <= ((long long)1 << lb)) {
            key32.resize(L);
            for (int k = 0; k < L; ++k) key32[k] = ((uint32_t)rc_store[b + k] << lb) | (uint32_t)k;
            std::sort(key32.begin(), key32.end());
            const uint32_t lm = (uint32_t)(((uint64_t)1 << lb) - 1);
            for (int k = 0; k < L; ++k) { rc_store[b + k] = (int)(key32[k] >> lb); rv_store[b + k] = val[key32[k] & lm]; }
            continue;
          }
          key.resize(L);
          for (int k = 0; k < L; ++k) key[k] = ((uint64_t)(unsigned)rc_store[b + k] << 32) | (uint64_t)(unsigned)k;
          std::sort(key.begin(), key.end());
          for (int k = 0; k < L; ++k) { rc_store[b + k] = (int)(key[k] >> 32); rv_store[b + k] = val[key[k] & 0xffffffffu]; }
        }
      };
      vector<std::thread> ws;
      for (int t = 1; t < TS; ++t) ws.emplace_back(sort_rows, t);
      sort_rows(0);
      for (auto& th : ws) th.join();
    }
    cp.dense_wt = false;
    cp.rp = rp_store.data();
    cp.rc = rc_store.data();
    cp.rv = rv_store.data();
  }
  const double T2 = het_now();
  if (hprof) het_mem_print("after weights:");
  // word windows: vlo/vhi = the words of a vertex's neighbours, the stored part of its rows (v31, see Ctx::B)
  cp.vlo.assign(n, std::numeric_limits<int>::max());
  cp.vhi.assign(n, 0);
  // (v44: the vertex ranges of the rest of the setup, by the rows' sizes when they are known)
  const vector<int> vrow = vranges(rp_store.empty() ? nullptr : rp_store.data());
  if (!rp_store.empty()) {  // v44: the first and last neighbour of every sorted row
    for (int x = 0; x < n; ++x)
      if (rp_store[x + 1] > rp_store[x]) { cp.vlo[x] = rc_store[rp_store[x]] >> 6; cp.vhi[x] = (rc_store[rp_store[x + 1] - 1] >> 6) + 1; }
  } else {
    het_par(ST, [&](int t) {
      const int x0 = vrow[t], x1 = vrow[t + 1];
      for (int e = 0; e < M; ++e) {
        const int a = uu[e], b = vv[e];
        if (a >= x0 && a < x1) { cp.vlo[a] = std::min(cp.vlo[a], b >> 6); cp.vhi[a] = std::max(cp.vhi[a], (b >> 6) + 1); }
        if (b >= x0 && b < x1) { cp.vlo[b] = std::min(cp.vlo[b], a >> 6); cp.vhi[b] = std::max(cp.vhi[b], (a >> 6) + 1); }
      }
    });
  }
  for (int i = 0; i < n; ++i) if (cp.vlo[i] > cp.vhi[i]) { cp.vlo[i] = 0; cp.vhi[i] = 0; }
  // v32: the rows (see Ctx::B).  The masks of the words of every vertex's neighbours, per 64-word chunk of its window;
  // gaps of at most run_gap words between stored words are stored too (HET_RUN_GAP).  Packed rows when the windows
  // are wide (on average 100 words or more: 6400 vertex numbers) and packing shrinks them at least 4.5 times (v41;
  // v32-v40: 2 times), or when the window rows of all threads would take more than a quarter of the memory and packing
  // at least halves them; else the windows (v31).  HET_ROWS=packed|dense
  // forces one.  HET_WINDOW_CHECK (tests): packed: an all-ones word before the stored words of every chunk and after
  // every row in every payload; windows: full-width rows, all ones outside the window.
  const bool wcheck = std::getenv("HET_WINDOW_CHECK") != nullptr;
  int run_gap = 1;
  if (const char* g = std::getenv("HET_RUN_GAP")) run_gap = std::max(0, std::atoi(g));
  vector<int> c0_store(n, 0), crank_store;
  vector<long long> coff_store(n + 1, 0), pb_store(n + 1, 0);
  vector<word> cmask_store;
  long long nzw_total = 0, seg_total = 0, stored_total = 0, win_total = 0;
  bool use_packed = false;
  for (int i = 0; i < n; ++i) win_total += cp.vhi[i] - cp.vlo[i];
  // v41: the gain packing must bring (windows / stored words) for packed rows: 2 when the windows would crowd the
  // memory, else 4.5 x max(1, mean degree / 400) (HET_PACK_GAIN replaces the 4.5).  Measured at 1 thread (windows /
  // packed time): mean degree 87-292: gain 4.2-4.7 0.99-1.03, 7.2-12.2 1.19-1.67; degree 350-475: gain 2.7-4.1
  // 0.68-0.91; degree 575 (a 9x10^4-point Gaussian blob): gain 4.9 0.71.  The local rows of packed rows' links grow
  // with the members times the link's words, and the members with the degree; dense rows also leave the windows few
  // empty words to skip.
  double pack_gain = 4.5;
  {
    // packed rows are worth building when the windows are wide or would crowd the memory (and when packing gains
    // enough, checked below); narrow windows go straight to v31's rows
    const char* fr = std::getenv("HET_ROWS");
    const bool force_p = fr && !std::strcmp(fr, "packed"), force_d = fr && !std::strcmp(fr, "dense");
    const long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    const double mem = (pages > 0 && psz > 0) ? (double)pages * (double)psz : 0.0;
    const int tc = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency());
    const bool crowd = mem > 0 && (double)win_total * sizeof(word) * (tc + 2) > 0.25 * mem;
    const bool wide = win_total >= 100LL * n || crowd;
    use_packed = force_p || (!force_d && wide);
    if (const char* g = std::getenv("HET_PACK_GAIN")) pack_gain = std::max(1.0, std::atof(g));
    const double mean_deg = n ? 2.0 * (double)M / n : 0.0;
    pack_gain *= std::max(1.0, mean_deg / 400.0);
    if (crowd) pack_gain = 2.0;
  }
  if (use_packed) {
    for (int i = 0; i < n; ++i) {
      int nc = 0;
      if (cp.vhi[i] > cp.vlo[i]) { c0_store[i] = cp.vlo[i] >> 6; nc = ((cp.vhi[i] - 1) >> 6) - c0_store[i] + 1; }
      coff_store[i + 1] = coff_store[i] + nc;
    }
    cmask_store.assign(std::max<long long>(coff_store[n], 1), 0);
    for (int e = 0; e < M; ++e) {
      const int a = uu[e], b = vv[e];
      const int ka = b >> 6, kb = a >> 6;
      cmask_store[coff_store[a] + ((ka >> 6) - c0_store[a])] |= word(1) << (ka & 63);
      cmask_store[coff_store[b] + ((kb >> 6) - c0_store[b])] |= word(1) << (kb & 63);
    }
    for (int i = 0; i < n; ++i) {
      int last = -1;
      for (long long e = coff_store[i]; e < coff_store[i + 1]; ++e) {
        word m = cmask_store[e];
        nzw_total += pc(m);
        const int base = (c0_store[i] + (int)(e - coff_store[i])) * 64;
        while (m) {
          const int k = base + __builtin_ctzll(m);
          m &= m - 1;
          if (last >= 0 && k - last - 1 > 0 && k - last - 1 <= run_gap)  // bridge the gap (last, k)
            for (int g = last + 1; g < k; ++g)
              cmask_store[coff_store[i] + ((g >> 6) - c0_store[i])] |= word(1) << (g & 63);
          last = k;
        }
      }
      for (long long e = coff_store[i]; e < coff_store[i + 1]; ++e) {
        stored_total += pc(cmask_store[e]);
        mask_runs_count(cmask_store[e], seg_total);
      }
    }
    const char* fr = std::getenv("HET_ROWS");
    if (!(fr && !std::strcmp(fr, "packed")) && pack_gain * (double)stored_total > (double)win_total) {  // gains little: windows
      use_packed = false;
      vector<word>().swap(cmask_store);
    }
  }
  // the rest with the context of the chosen layout (each layout compiles to its own code)
  auto finish = [&](auto tag) -> int {
    using C = typename decltype(tag)::type;
    C c;
    static_cast<CtxPre&>(c) = std::move(cp);
    c.wcheck = wcheck;
    c.local = c.local_cfg < 0 ? C::packed : c.local_cfg != 0;


    long long top = c.GW;  // payload arrays start with GW unused words
    if (c.packed) {
      crank_store.assign(std::max<long long>(coff_store[n], 1), 0);
      for (int i = 0; i < n; ++i) {
        pb_store[i] = top;
        long long pos = 0;
        for (long long e = coff_store[i]; e < coff_store[i + 1]; ++e) {
          if (wcheck) ++pos;  // poisoned word before the chunk's stored words
          crank_store[e] = (int)pos;
          pos += pc(cmask_store[e]);
        }
        if (wcheck) ++pos;  // poisoned word after the row
        top += pos;
      }
    } else {
      for (int i = 0; i < n; ++i) {
        if (wcheck) pb_store[i] = top + (long long)i * c.GW + c.vlo[i];  // full-width rows
        else { pb_store[i] = top; top += c.vhi[i] - c.vlo[i]; }
      }
      if (wcheck) top += (long long)n * c.GW;
    }
    pb_store[n] = top;
    vector<long long> rb0_store;
    if (!c.packed) {
      rb0_store.resize(n);
      for (int i = 0; i < n; ++i) rb0_store[i] = pb_store[i] - c.vlo[i];
    }
    c.rb0 = rb0_store.data();
    c.c0 = c0_store.data();
    c.coff = coff_store.data();
    c.cmask = cmask_store.data();
    c.crank = crank_store.data();
    c.pb = pb_store.data();
    const size_t total = (size_t)top;
    if (ST > 1 && total >= ((size_t)1 << 20)) {  // (v44: B and KB zeroed side by side)
      std::thread zt([&] { c.KB.assign(total, 0); });
      c.B.assign(total, 0);
      zt.join();
    } else {
      c.B.assign(total, 0);
      c.KB.assign(total, 0);
    }
    // (KBnz is read by the events of the window rows only: packed rows, with local indices, do not keep it.  Neither
    // it nor the cold scans' KB-first test pays on rows of at most 64 words (under 4096 vertices), where little is
    // skipped: 2-5% and 3% slower on fastbench's small high-dimensional cases, R^10 330, R^8 300, S^3 1000)
    const bool wide = c.GW > 64;
    c.use_nz = !c.packed && wide && !(std::getenv("HET_KBNZ") && std::getenv("HET_KBNZ")[0] == '0');
    c.nz_late = !(std::getenv("HET_NZ_LATE") && std::getenv("HET_NZ_LATE")[0] == '0');
    c.scan_kb_first = wide && !(std::getenv("HET_SCAN2") && std::getenv("HET_SCAN2")[0] == '0');
    c.v45_short = !(std::getenv("HET_V45SC") && std::getenv("HET_V45SC")[0] == '0');
    c.v45_ovl = !(std::getenv("HET_OVL2") && std::getenv("HET_OVL2")[0] == '0');
    if (c.use_nz) c.KBnz.assign(total / 64 + 2, 0);
    if (wcheck) {
      std::fill(c.B.begin() + c.GW, c.B.end(), ~word(0));
      for (int i = 0; i < n; ++i) {
        if (c.packed) {
          for (long long e = coff_store[i]; e < coff_store[i + 1]; ++e)
            for (int j = 0; j < pc(cmask_store[e]); ++j) c.B[pb_store[i] + crank_store[e] + j] = 0;
        } else {
          for (int k = c.vlo[i]; k < c.vhi[i]; ++k) c.B[pb_store[i] + (k - c.vlo[i])] = 0;
        }
      }
      c.KB = c.B;
    }
    if (hprof) {
      if (c.packed)
        fprintf(stderr, "het rows: packed, %zu words per bitset (%.1f per vertex: %.1f words with neighbours, gaps <= %d "
                "words stored, %.1f runs); windows %.1f words; full rows %d\n", total, n ? (double)(total - c.GW) / n : 0.0,
                n ? (double)nzw_total / n : 0.0, run_gap, n ? (double)seg_total / n : 0.0,
                n ? (double)win_total / n : 0.0, c.GW);
      else
        fprintf(stderr, "het rows: windows, %zu words per bitset (%.1f per vertex); full rows %d\n", total,
                n ? (double)(total - c.GW) / n : 0.0, c.GW);
    }
    vector<int> deg;
    vector<double> maxv;
    if (!dense_mat) {  // v44: from the sorted rows (the bits) and the arrays made from the rows in edge order
      deg.swap(deg_pre);
      maxv.swap(maxv_pre);
      het_par(ST, [&](int t) {
        for (int x = vrow[t]; x < vrow[t + 1]; ++x)
          for (int k = rp_store[x]; k < rp_store[x + 1]; ++k) {
            const int y = rc_store[k];
            c.B[c.word_idx(x, y >> 6)] |= word(1) << (y & 63);
          }
      });
    } else {  // the n x n matrix (dense graphs, no rows): by vertex ranges, every thread through all edges in order
      deg.assign(n, 0);
      maxv.assign(n, -INF);
      het_par(ST, [&](int t) {
        const int x0 = vrow[t], x1 = vrow[t + 1];
        for (int e = 0; e < M; ++e) {
          const int a = uu[e], b = vv[e];
          if (a >= x0 && a < x1) {
            Wt_store[(size_t)a * n + b] = w[e];
            c.B[c.word_idx(a, b >> 6)] |= word(1) << (b & 63);
            ++deg[a];
            maxv[a] = std::max(maxv[a], w[e]);
          }
          if (b >= x0 && b < x1) {
            Wt_store[(size_t)b * n + a] = w[e];
            c.B[c.word_idx(b, a >> 6)] |= word(1) << (a & 63);
            ++deg[b];
            maxv[b] = std::max(maxv[b], w[e]);
          }
        }
      });
    }
  #ifdef HET_STATS
    {  // occupancy of the rows: words of the window, words with neighbours, runs, stored words
      long long win = 0;
      for (int i = 0; i < n; ++i) win += c.vhi[i] - c.vlo[i];
      fprintf(stderr, "het stats rows: window %.1f words, words with neighbours %.1f, runs %.1f, stored %.1f per row "
              "(gap %d; %s)\n", (double)win / n, (double)nzw_total / n, (double)seg_total / n,
              (double)(total - c.GW) / n, run_gap, c.packed ? "packed" : "windows");
    }
  #endif
    c.ecc_order.resize(n);
    for (int i = 0; i < n; ++i) c.ecc_order[i] = i;
    std::sort(c.ecc_order.begin(), c.ecc_order.end(), [&](int x, int y) {
      if (deg[x] != deg[y]) return deg[x] > deg[y];
      return maxv[x] < maxv[y];
    });
    // nearest neighbours of every vertex (smallest edge values): apex hints for neighbourhood sets
    const int KNN = KNN0;
    vector<int> knn_store;
    if (!dense_mat) knn_store.swap(knn_pre);  // (v44: made from the rows in edge order)
    else {
      knn_store.assign((size_t)n * KNN, -1);
      vector<double> kw((size_t)n * KNN, INF);
      auto ins = [&](int x, int y, double wv) {
        double* Wk = &kw[(size_t)x * KNN];
        int* Ik = &knn_store[(size_t)x * KNN];
        if (!(wv < Wk[KNN - 1])) return;
        int p = KNN - 1;
        while (p > 0 && Wk[p - 1] > wv) { Wk[p] = Wk[p - 1]; Ik[p] = Ik[p - 1]; --p; }
        Wk[p] = wv; Ik[p] = y;
      };
      het_par(ST, [&](int t) {  // (v44: by vertex ranges, every thread through all edges in order)
        const int x0 = vrow[t], x1 = vrow[t + 1];
        for (int e = 0; e < M; ++e) {
          const int a = uu[e], b = vv[e];
          if (a >= x0 && a < x1) ins(a, b, w[e]);
          if (b >= x0 && b < x1) ins(b, a, w[e]);
        }
      });
    }
    c.knn = knn_store.data();
    c.deg0 = deg.data();
    c.KNN = KNN;
    for (int i = 0; i < 40; ++i) c.hint[i] = -1;
    c.Cs.assign(c.GW, 0);
    c.vis.assign(c.GW, 0);
    c.fr.assign(c.GW, 0);
    c.nx.assign(c.GW, 0);
    c.ovl_idx.assign(n, -1);
    c.Kany.assign(c.GW, 0);
    c.tjoin.assign(n, 0.0);
    c.tstamp.assign(n, 0);
    c.dbuf.assign(32, vector<word>(c.GW, 0));
    c.bind();
    const double T3 = het_now();
    if (hprof) het_mem_print("after rows, knn:");
    const double T4 = het_now();
    auto drop_bits = [&](C& x, int e) {
      int a = uu[e], b = vv[e];
      x.B[x.word_idx(a, b >> 6)] &= ~(word(1) << (b & 63));
      x.B[x.word_idx(b, a >> 6)] &= ~(word(1) << (a & 63));
    };
    // ---- static parts of the certificates in parallel, decisions in order.  Blocks of edges are
    // claimed in increasing order; a worker keeps its own copy of B and walks forward through
    // the order (dropping every edge it passes).  The sequential pass consumes finished blocks and,
    // while the next block is not ready, claims and computes blocks itself.
    int T = threads;
    const bool force = T < 0;  // negative: exactly |threads| threads even for small inputs (tests)
    if (force) T = -T;
    if (T == 0) T = (int)std::thread::hardware_concurrency();
    if (T < 1) T = 1;
    if (!force && M < 2048) T = 1;
    // v35: out-of-order pass for sparse graphs (two edges depend on each other only when the union of their ends is a
    // clique of the input graph: about the density of the graph for two random edges); HET_OOO=1|0 forces it on / off
    bool ooo = false;
    // The out-of-order pass for sparse graphs (v35: density at most 1%; two edges depend on each other only when the
    // union of their ends is a clique).  v36 tried a rule from a deterministic sample of the order (HET_OOO_RULE=sample):
    // D = the share of positions that depend on one of the 15 positions before them (four ends pairwise adjacent in
    // the input graph), L = the mean size of the edge's link at its value; the pass when D <= 5% or L * (p - 1) >= 100
    // (p the top degree kept).  On ten new inputs it was no better than either fixed choice (results/rule_v36.txt):
    // which mode is faster changes along the order (results/tenths_v36.txt).  So v35's rule stays the default.
    double rule_D = -1, rule_L = -1, rule_t = 0;
    int rule_S = 0;
    if (T > 1 && M >= 65536) {
      const char* hr = std::getenv("HET_OOO_RULE");
      const bool by_density = !(hr && std::strcmp(hr, "sample") == 0);
      if (by_density) {
        ooo = (double)M <= 0.01 * (double)n * (double)(n - 1) / 2.0;
      } else {
        const int Wn = 15;
        rule_t = het_now();
        rule_S = (int)std::min<long long>(1024, 256 + M / 4096);
        long long ndep = 0, lsum = 0;
        // (adjacency in the input graph: B holds every edge now)
        auto adj = [&](int x, int y) -> bool {
          if (x == y) return true;
          const int k = y >> 6;
          if (k < c.vlo[x] || k >= c.vhi[x]) return false;
          const long long q = c.word_pos(x, k);
          return q >= 0 && ((c.Bd[c.rowb(x) + q] >> (y & 63)) & 1);
        };
        for (int j = 0; j < rule_S; ++j) {
          const long long i = Wn + (long long)j * (M - 1 - Wn) / std::max(1, rule_S - 1);
          const int e = order[i], a = uu[e], b = vv[e];
          const double s = w[e];
          if (!c.dense_wt) {  // the sorted rows of a and b, merged
            int pa = c.rp[a], ea = c.rp[a + 1], pb = c.rp[b], eb = c.rp[b + 1];
            while (pa < ea && pb < eb) {
              const int ya = c.rc[pa], yb = c.rc[pb];
              if (ya < yb) ++pa;
              else if (yb < ya) ++pb;
              else { lsum += std::max(c.rv[pa], c.rv[pb]) <= s; ++pa; ++pb; }
            }
          } else {
            c.set_range_and_Cs(a, b);  // the common neighbours in the input graph
            const double* Wa = c.Wt + (size_t)a * n;
            const double* Wb = c.Wt + (size_t)b * n;
            for (int k = c.rlo; k < c.rhi; ++k)
              for (word m = c.Cs[k]; m; m &= m - 1) {
                const int y = (k << 6) + __builtin_ctzll(m);
                lsum += std::max(Wa[y], Wb[y]) <= s;
              }
          }
          for (int t = 1; t <= Wn; ++t) {
            const int f = order[i - t], x = uu[f], y = vv[f];
            if (adj(a, x) && adj(a, y) && adj(b, x) && adj(b, y)) { ++ndep; break; }
          }
        }
        rule_D = (double)ndep / rule_S;
        rule_L = (double)lsum / rule_S;
        const int p = 31 - __builtin_clz((unsigned)std::max(1, c.qmask));
        ooo = rule_D <= 0.05 || rule_L * (p - 1) >= 100.0;
        rule_t = het_now() - rule_t;
      }
    }
    if (T > 1) {
      const char* ho = std::getenv("HET_OOO");
      if (ho) ooo = ho[0] != '0';
    }
    // v37: the hybrid: walker mode and out-of-order segments in turn (see walker_mode), the default with 2+ threads and
    // 65536+ edges (HET_HYB=0: v36's choice above; HET_HYB=1: also below 65536 edges).  A schedule (tests and
    // measurements): HET_HYB_SEQ=WOOW... (the order cut into that many segments, one mode each), HET_HYB_AT=f (walkers
    // before f * M, the pass from there).  HET_OOO=1|0 forces one mode throughout.
    bool hyb = false;
    const bool sparse = (double)M <= 0.01 * (double)n * (double)(n - 1) / 2.0;  // (v35's rule for the pass)
    // v38: a sparse graph whose bitset takes 32 MB or more keeps v36's choice, the pass alone: there the walkers' copies
    // of B (two with 2 threads) cost more than walker mode gains (results/sparse_v38.txt: 10^5-point tori and spheres,
    // 43-54 MB per bitset, were 3-11% slower with walkers first; the walkers-first gains were all below 24 MB), and the
    // memory stays v36's.  HET_HYB=1 still turns the hybrid on.
    const double bitset_mb = (double)total * sizeof(word) / 1048576.0;
    const bool big_sparse = sparse && bitset_mb >= 32.0;
    // In a dense graph simultaneous edge certificates frequently depend on one another.
    // Avoid probing the out-of-order pass here: a short probe can measure the walkers'
    // cached answers, then switch to a much slower pass once that cache runs out.
    const bool very_dense = (double)M >= 0.25 * (double)n * (n - 1) / 2.0;
    if (T > 1 && M > 0 && !std::getenv("HET_OOO")) {
      const char* hh = std::getenv("HET_HYB");
      if (std::getenv("HET_HYB_SEQ") || std::getenv("HET_HYB_AT") || (hh && hh[0] != '0')) hyb = true;
      else if (!hh && M >= 65536 && !big_sparse && !very_dense) hyb = true;
      if (hyb) ooo = false;
    }
    // Each walker replays all earlier removals on its own bitset. Limit this
    // duplication for automatic dense runs; explicit thread counts still win.
    if (threads == 0 && very_dense && !hyb && !ooo) T = std::min(T, 4);
    if (hprof && big_sparse && !hyb)
      fprintf(stderr, "het_trim: sparse graph, bitset %.1f MB >= 32: the out-of-order pass alone (v38)\n", bitset_mb);
    if (hprof && rule_S > 0)
      fprintf(stderr, "het_trim: rule (%d sampled positions, %.2f ms): dependent on one of the 15 before %.3f, link at the "
              "edge's time %.1f -> %s\n", rule_S, 1e3 * rule_t, rule_D, rule_L, ooo ? "out-of-order pass" : "walkers");
    // v31: every thread beyond the first holds a copy of B (with the sequential pass's own helper copy: T + 2 bitsets of
    // `total` words).  Fewer threads when those copies would take more than 60% of the physical memory; the decisions
    // do not depend on the number of threads.
    if (!force && T > 1 && !ooo) {
      const long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
      if (pages > 0 && psz > 0) {
        const double mem = (double)pages * (double)psz, copy = (double)total * sizeof(word);
        const int tmax = std::max(1, (int)(0.6 * mem / std::max(copy, 1.0)) - 2);
        if (T > tmax) {
          if (hprof) fprintf(stderr, "het threads: %d -> %d (bitset copies of %.0f MB)\n", T, tmax, copy / 1e6);
          T = tmax;
        }
      }
    }
    if (std::getenv("HET_MAIN1")) { T = 1; ooo = false; hyb = false; }  // (v48 measurements: the main loop on one thread)
    uint8_t* alive = keep_out;  // v34: the keep mask is written in place (no copy of M bytes)
    if (M) std::memset(alive, 1, (size_t)M);
    vector<std::thread> pool;
    // v34 (HET_PROF): where the sequential pass spends its time (cycles): certificates, static blocks it computes itself,
    // waiting for a block that another thread holds
    unsigned long long cyc_cert = 0, cyc_steal = 0, cyc_wait = 0;
    long long steal_blocks = 0;
    const int BLK = 256;
    const int NB = (M + BLK - 1) / BLK;
    // v35 (HET_PROF): the out-of-order pass, summed over the threads
    unsigned long long oo_cert = 0, oo_wait = 0, oo_dep = 0, oo_claim = 0;
    long long oo_nwait = 0, oo_ngwait = 0, oo_groups = 0, oo_ndep = 0, oo_slow = 0;
    long long oo_hand = 0, oo_hfail = 0, oo_casc = 0;  // v36 (HET_PROF): edges handed to another thread, fallbacks
    bool oo_aff = false;
    // v34: the static results of the blocks live in a ring of RB blocks: a block may be computed only while it is fewer
    // than RB blocks ahead of the sequential pass (v33: 9 bytes per edge for all M edges, 0.4 GB at 10^6 points)
    const int RB = std::max(64, std::min(NB, 4096));
    const size_t RE = (size_t)RB * BLK;  // edges in the ring
    vector<int8_t> scode, satt;  // v36: satt = the walker's att_state (see Ctx::att_state)
    vector<int> sap, sc2;
    std::unique_ptr<std::atomic<char>[]> done;
    if (T > 1 && !ooo) {
      scode.assign(RE, (int8_t)C::S_UNKNOWN);
      satt.assign(RE, 0);
      sap.assign(RE, -1);
      sc2.assign(RE, -1);
      done.reset(new std::atomic<char>[NB]);
      for (int j = 0; j < NB; ++j) done[j].store(0);
    }
    struct NoHyb { enum : int { on = 0 }; };
    // v37: the hybrid's interface for walker_mode (filled in the out-of-order block, which owns the pass's state)
    struct HybIf {
      enum : int { on = 1 };
      std::atomic<long long> state{0};  // epoch * 4 + mode: 0 walkers, 1 an out-of-order segment, 2 finished
      std::function<void(int)> o_work;  // thread t >= 1: certify in the current out-of-order segment
      std::function<std::pair<int, long long>(long long)> next;  // (thread 0) mode and end of the segment at i
      std::function<void(long long, long long)> o_seg;  // (thread 0) run an out-of-order segment
      std::function<void()> resume_w;  // (thread 0) the walkers go on
      std::function<void(int)> idle;  // a walker with no block to claim
      // v38: the walkers (copies of B) are made when walker mode is first needed (lazy: sparse graphs start in the
      // pass), and freed again after the policy rejected walker mode (free_walkers) once every walker thread is known
      // to be out of its block (o_all_joined: each joined the last out-of-order segment)
      bool lazy = false;
      bool free_walkers = false;
      std::function<bool()> o_all_joined;
      // v45: the walkers' static parts (cycles on their own clocks, positions), for the policy's estimate of the pass
      std::atomic<unsigned long long> st_cyc{0};
      std::atomic<long long> st_pos{0};
      std::atomic<int>* claim = nullptr;  // (v45) the walkers' next block to claim: their static parts reach claim * blk
      int blk = 1;
      void finish() { state.store((state.load() & ~3LL) + 4 + 2, std::memory_order_release); }
    };
    // v37: walker mode (v34) as a generic lambda.  H: NoHyb (walker mode throughout: v36's code) or HybIf (the hybrid:
    // walker segments and out-of-order segments in turn, as H->next chooses)
    auto walker_mode = [&](auto* H) {
    using HT = typename std::remove_pointer<decltype(H)>::type;
    constexpr bool HY = HT::on != 0;
    std::atomic<int> next_claim{0};
    std::atomic<int> consumed{0};  // blocks the sequential pass has finished
    if constexpr (HY) { H->claim = &next_claim; H->blk = BLK; }
    struct Walker { C x; int pos = 0; bool ready = false; };
    auto make_walker = [&](Walker& wk) {
      C& x = wk.x;
      x.n = c.n; x.M = c.M; x.GW = c.GW; x.qmask = c.qmask;
      x.max_link = c.max_link; x.max_events = c.max_events; x.max_cycle = c.max_cycle; x.max_tri = c.max_tri;
      x.adaptive = c.adaptive; x.exact_small_top = c.exact_small_top; x.exact_small_sub = c.exact_small_sub;
      x.local = c.local;
      x.adapt_tries = c.adapt_tries; x.adapt_ratio = c.adapt_ratio;
      x.prefetch = c.prefetch; x.fused_hint = c.fused_hint;
      x.pick_max = c.pick_max; x.acc_div = c.acc_div; x.cmax = c.cmax; x.npicks = c.npicks;
      x.eu = c.eu; x.ev = c.ev; x.ew = c.ew; x.Wt = c.Wt; x.ehint = c.ehint;
      x.dense_wt = c.dense_wt; x.rp = c.rp; x.rc = c.rc; x.rv = c.rv;
      x.ecc_order = c.ecc_order; x.vlo = c.vlo; x.vhi = c.vhi;
      x.knn = c.knn; x.KNN = c.KNN; x.deg0 = c.deg0;
      x.c0 = c.c0; x.coff = c.coff; x.cmask = c.cmask; x.crank = c.crank; x.pb = c.pb; x.rb0 = c.rb0; x.wcheck = c.wcheck;
      for (int i = 0; i < 40; ++i) x.hint[i] = -1;
      x.B = c.B;  // all edges present (v30: the walkers are made before the sequential pass changes B)
      x.bind();
      // (v27: no kept-edge state: the static part reads only B; KB, Kany, kept, tjoin, tstamp are used by the
      // dynamic part, in the sequential pass's own context)
      x.Cs.assign(c.GW, 0); x.vis.assign(c.GW, 0); x.fr.assign(c.GW, 0); x.nx.assign(c.GW, 0);
      x.ovl_idx.assign(n, -1);
      x.dbuf.assign(32, vector<word>(c.GW, 0));
      wk.pos = 0;
      wk.ready = true;
    };
    std::unique_ptr<std::atomic<unsigned long long>[]> dec_stat(new std::atomic<unsigned long long>[10]);
    unsigned long long dec_seq[10] = {0};
    for (int k = 0; k < 10; ++k) dec_stat[k].store(0);
    const bool prof2 = hprof && std::getenv("HET_PROF")[0] == '2';
    auto do_block = [&](Walker& wk, int j) {
      const unsigned long long tb0 = (prof2 || HY) ? __rdtsc() : 0;
      struct StT { HT* h; unsigned long long t0; long long n; ~StT() {
        if constexpr (HT::on != 0) { h->st_cyc.fetch_add(__rdtsc() - t0, std::memory_order_relaxed); h->st_pos.fetch_add(n, std::memory_order_relaxed); } } };
      StT stt{H, tb0, (long long)(std::min(M, (j + 1) * BLK) - j * BLK)};
      (void)stt;
      struct BlkT { std::atomic<unsigned long long>* d; unsigned long long t0; int k; bool on;
                    ~BlkT() { if (on) d[k].fetch_add(__rdtsc() - t0); } };
      BlkT bt{dec_stat.get(), tb0, (int)std::min<long long>(9, (long long)j * BLK * 10 / std::max(1, M)), prof2};
      const int start = j * BLK, end = std::min(M, start + BLK);
      // (v47: the words these drops change, 16 edges ahead: a walker catching up over blocks the others did reads
      // none of those rows, and each drop was two dependent misses)
      while (wk.pos < start) {
        if (wk.pos + 16 < start) {
          const int f = order[wk.pos + 16];
          wk.x.pf_drop1(uu[f], vv[f]);
          if constexpr (!C::packed) wk.x.pf_drop2(uu[f], vv[f], wk.x.B.data());
        }
        if constexpr (C::packed)
          if (wk.pos + 8 < start) {
            const int f = order[wk.pos + 8];
            wk.x.pf_drop2(uu[f], vv[f], wk.x.B.data());
          }
        drop_bits(wk.x, order[wk.pos++]);
      }
      for (int i = start; i < end; ++i) {
        const int e = order[i];
        if (wk.x.prefetch) {  // (v34) the edges 12, 8 and 4 places ahead: endpoints, index entries, rows
          if (i + 12 < end) { const int f = order[i + 12]; __builtin_prefetch(&uu[f]); __builtin_prefetch(&vv[f]); wk.x.pf_hint_entry(f); }
          if (i + 8 < end) { const int f = order[i + 8]; wk.x.pf_index(uu[f]); wk.x.pf_index(vv[f]); wk.x.pf_hint_index(f); }
          if (i + 4 < end) {
            const int f = order[i + 4];
            wk.x.pf_rows(uu[f], vv[f], wk.x.B.data());
            wk.x.pf_hint_row(f, uu[f], vv[f], wk.x.B.data());
          }
        }
        int ap = -1, c2 = -1;
        const size_t r = (size_t)i % RE;
        scode[r] = (int8_t)(wk.x.local ? wk.x.static_check_l(e, ap, c2) : wk.x.static_check(e, ap, c2));
        satt[r] = (int8_t)wk.x.att_state;
        sap[r] = ap;
        sc2[r] = c2;
        drop_bits(wk.x, e);
      }
      wk.pos = end;
      done[j].store(1, std::memory_order_release);
    };
    Walker mainwk;
    // v30: every walker's copy of B is made here, before the sequential pass starts dropping edges from c.B (v29 kept
    // one more copy, B0, for walkers made later)
    vector<Walker> pw(T > 1 ? T - 1 : 0);
    // v38 (hybrid, lazy): the walkers are made at the first walker segment, from c.B there (at a value boundary after
    // the pass, c.B holds exactly the edges at and after that position, as a walker's copy does; v29 kept B0 for this)
    bool lazy = false;
    if constexpr (HY) lazy = H->lazy;
    std::atomic<bool> wready{false};
    auto make_walkers_at = [&](int at) {
      for (auto& wk : pw) { make_walker(wk); wk.pos = at; }
      make_walker(mainwk);
      mainwk.pos = at;
      wready.store(true, std::memory_order_release);
    };
    if (T > 1) {
      if (!lazy) make_walkers_at(0);
      for (int t = 1; t < T; ++t)
        pool.emplace_back([&, t]() {
          Walker& wk = pw[t - 1];
          if constexpr (!HY) {
            while (true) {
              int j = next_claim.fetch_add(1);
              if (j >= NB) break;
              // (the ring slots of block j are free once block j - RB is consumed)
              while (j >= consumed.load(std::memory_order_acquire) + RB) std::this_thread::yield();
              do_block(wk, j);
            }
          } else {
            // v37 (hybrid): a block is claimed only when its ring slots are free (no claim is held while waiting, so
            // the thread can leave for an out-of-order segment at any time); in such a segment the thread certifies
            // edges with the others (H->o_work) and comes back when the walkers resume
            long long seen = -1;
            while (true) {
              const long long hs = H->state.load(std::memory_order_acquire);
              const int md = (int)(hs & 3);
              if (md == 2) break;
              if (md == 1) {
                if ((hs >> 2) != seen) { seen = hs >> 2; H->o_work(t); }
                else std::this_thread::yield();
                continue;
              }
              if (!wready.load(std::memory_order_acquire)) { H->idle(t); continue; }  // (v38: not made yet / freed)
              int j = next_claim.load(std::memory_order_acquire);
              if (j >= NB || j >= consumed.load(std::memory_order_acquire) + RB) { H->idle(t); continue; }
              if (!next_claim.compare_exchange_weak(j, j + 1, std::memory_order_acq_rel)) continue;
              do_block(wk, j);
            }
          }
        });
    }
    vector<int> pending;  // kept edges of the current value: present until the value drops
    const bool pf2 = !(std::getenv("HET_PF2") && std::getenv("HET_PF2")[0] == '0');  // (measurements)
    const bool nzl = !C::packed && c.KBnzd && c.use_nz && c.nz_late;  // (v47: KBnz guides the joiners' scan)
    double cur_val = INF;
    long long walk_recomp = 0;  // (HET_PROF) attachments the walkers gave up and one thread tries
    unsigned long long tq0 = prof2 ? __rdtsc() : 0;
    int qdec = 0;
    // v37 (hybrid): the segments [i, seg_end) of the order run in walker mode (this loop) or as out-of-order segments
    // (H->o_seg: every thread certifies whole edges, taking the static part from the walkers' ring where it is there)
    long long seg_end = HY ? 0 : M;
    bool resume = false;  // the first position after an out-of-order segment: its block must be ready
    bool in_o = false;    // (hybrid) out-of-order segments since the last walker segment
    for (int i = 0; i < M; ++i) {
      if constexpr (HY) {
        while (i == seg_end && i < M) {
          const std::pair<int, long long> d = H->next(i);
          if (d.first == 1) {
            if (!in_o) {  // the kept edges of the last value go to KB (as at the next position)
              for (int f : pending) {
                drop_bits(c, f);
                int a = uu[f], b = vv[f];
                c.kb_set(c.word_idx(a, b >> 6), word(1) << (b & 63));
                c.kb_set(c.word_idx(b, a >> 6), word(1) << (a & 63));
                c.Kany[a >> 6] |= word(1) << (a & 63);
                c.Kany[b >> 6] |= word(1) << (b & 63);
              }
              pending.clear();
              cur_val = INF;
              in_o = true;
            }
            H->o_seg(i, d.second);
            i = (int)d.second;
            seg_end = i;
            // v38: walkers the policy no longer wants are freed (every walker thread has left its block for the pass)
            if (H->free_walkers && wready.load(std::memory_order_acquire) && H->o_all_joined()) {
              wready.store(false, std::memory_order_release);
              for (auto& wk : pw) vector<word>().swap(wk.x.B);
              vector<word>().swap(mainwk.x.B);
              H->free_walkers = false;
            }
          } else {
            if (in_o || !wready.load(std::memory_order_acquire)) {
              // before the walkers go on: blocks before i's are done, and none is claimed below it; the walkers are made
              // here if they are not there (v38: lazy start, or freed)
              const int k = i / BLK;
              if (!wready.load(std::memory_order_acquire)) make_walkers_at(i);
              consumed.store(k, std::memory_order_release);
              int j = next_claim.load(std::memory_order_acquire);
              while (j < k && !next_claim.compare_exchange_weak(j, k, std::memory_order_acq_rel)) {}
              H->resume_w();
              in_o = false;
              resume = true;
            }
            seg_end = d.second;
          }
        }
        if (i >= M) break;
      }
      if (prof2) {
        const int d = (int)std::min<long long>(9, (long long)i * 10 / std::max(1, M));
        if (d != qdec) { const unsigned long long t = __rdtsc(); dec_seq[qdec] += t - tq0; tq0 = t; qdec = d; }
      }
      const int e = order[i];
      if (T > 1 && (i % BLK == 0 || (HY && resume))) {
        resume = false;
        const int k = i / BLK;
        consumed.store(k, std::memory_order_release);  // blocks before k are finished: their ring slots are free
        while (!done[k].load(std::memory_order_acquire)) {
          int j = next_claim.load(std::memory_order_relaxed);
          // claim the next block only if its ring slots are free (else wait for the worker that holds block k)
          if (j < NB && j < k + RB && next_claim.compare_exchange_weak(j, j + 1)) {
            const unsigned long long t0 = (hprof || HY) ? __rdtsc() : 0;
            do_block(mainwk, j);
            if (hprof || HY) { cyc_steal += __rdtsc() - t0; ++steal_blocks; }
          } else {
            const unsigned long long t0 = (hprof || HY) ? __rdtsc() : 0;
            std::this_thread::yield();
            if (hprof || HY) cyc_wait += __rdtsc() - t0;
          }
        }
      }
      if (c.prefetch) {  // (v34) the edges 12, 8 and 4 places ahead: endpoints and values, index entries, rows (B, KB)
        if (i + 12 < M) {
          const int f = order[i + 12];
          __builtin_prefetch(&uu[f]); __builtin_prefetch(&vv[f]); __builtin_prefetch(&w[f]);
          c.pf_hint_entry(f);
        }
        // a cone found by the static part, with late joiners: its apex's row is checked against them (its index entries
        // 8 places ahead, its words 4 places ahead)
        auto cone_apex = [&](int at) -> int {
          if (T <= 1 || !done[at / BLK].load(std::memory_order_relaxed)) return -1;
          const size_t r = (size_t)at % RE;
          const int ap = sap[r];
          return (scode[r] == C::S_CONE && ap >= 0 && ap < n) ? ap : -1;
        };
        // v45: a static part from the walkers that needs no link here (a cone; an empty link with H0 asked; a failure
        // or give-up with degrees above 1 asked: certify_dyn's short ways) needs no B rows and no hint: only the KB
        // rows for the joiners
        auto no_link = [&](int at) -> bool {
          if (!pf2 || T <= 1 || !pending.empty() || !done[at / BLK].load(std::memory_order_relaxed)) return false;
          const int cd = scode[(size_t)at % RE];
          return cd == C::S_CONE || (cd == C::S_EMPTY && c.need(-1)) ||
                 ((cd == C::S_FAIL || cd == C::S_UNKNOWN) && (c.qmask & ~3));
        };
        if (i + 8 < M) {
          const int f = order[i + 8], fa = uu[f], fb = vv[f];
          c.pf_index(fa);
          c.pf_index(fb);
          if (!no_link(i + 8)) c.pf_hint_index(f);
          if (tb(c.Kany.data(), fa) || tb(c.Kany.data(), fb)) {
            const int ap = cone_apex(i + 8);
            if (ap >= 0) c.pf_index(ap);
            if (nzl) c.pf_nz1(fa, fb);
          }
          __builtin_prefetch(&alive[f], 1);
        }
        if (i + 4 < M) {
          const int f = order[i + 4], fa = uu[f], fb = vv[f];
          // v47: the two words of c.B its removal or its move to KB changes (with T > 1 nothing here reads its B rows
          // for a cone: these words were the sequential pass's slowest stores, a quarter of its samples at 2 threads)
          c.pf_drop1(fa, fb);
          if constexpr (!C::packed) c.pf_drop2(fa, fb, c.B.data());
          if (!no_link(i + 4)) {
            c.pf_rows(fa, fb, c.B.data());
            c.pf_hint_row(f, fa, fb, c.B.data());
          }
          if (tb(c.Kany.data(), fa) || tb(c.Kany.data(), fb)) {
            if (nzl) c.pf_nz2(fa, fb);  // (v47: the KB words that are not zero, and those of B)
            else c.pf_rows(fa, fb, c.KB.data());
            const int ap = cone_apex(i + 4);
            if constexpr (C::packed)
              if (ap >= 0)
                for (long long p = c.pb[ap], q = c.pb[ap + 1]; p < q; p += 8) {
                  __builtin_prefetch(c.B.data() + p);
                  __builtin_prefetch(c.KB.data() + p);
                }
          }
        }
        if constexpr (C::packed)
          if (i + 2 < M) {  // (v47: packed rows: the words, their chunk entries prefetched two places before)
            const int f = order[i + 2];
            c.pf_drop2(uu[f], vv[f], c.B.data());
          }
      }
      if (w[e] < cur_val) {
        for (int f : pending) {
          drop_bits(c, f);
          int a = uu[f], b = vv[f];
          c.kb_set(c.word_idx(a, b >> 6), word(1) << (b & 63));
          c.kb_set(c.word_idx(b, a >> 6), word(1) << (a & 63));
          c.Kany[a >> 6] |= word(1) << (a & 63);
          c.Kany[b >> 6] |= word(1) << (b & 63);
        }
        pending.clear();
        cur_val = w[e];
      }
      ++c.st[0];
      bool cert;
      const unsigned long long tc0 = (hprof || cyc_path) ? __rdtsc() : 0;
      if (c.fixed && c.fixed[e]) cert = false;  // (v39: kept without a certificate)
      else if (T > 1) {
        const size_t r = (size_t)i % RE;
        int code = scode[r];
        bool recompute = !pending.empty();
        // v36: the walkers give up the static attachment by their own counts; the sequential pass keeps the single
        // context's counts (every position in order) and applies its verdict: a tried attachment that one thread would
        // have given up is unknown (not counted); one the walker gave up that one thread would try is computed here.
        // So the decisions are those of one thread (v34/v35: only without give-ups).
        if (!recompute && c.adaptive) {
          if (satt[r] == 1) {
            if (c.give_up()) code = C::S_UNKNOWN;
            else { ++c.oac_try; if (code == C::S_OK) ++c.oac_ok; }
          } else if (satt[r] == 2) {
            if (!c.give_up()) { recompute = true; ++walk_recomp; }
          }
        }
        cert = c.local ? c.certify_dyn_l(e, code, sap[r], sc2[r], recompute)
                       : c.certify_dyn(e, code, sap[r], sc2[r], recompute);
      } else cert = c.local ? c.certify_dyn_l(e, 0, -1, -1, true) : c.certify_dyn(e, 0, -1, -1, true);
      if (hprof) cyc_cert += __rdtsc() - tc0;
      if (cyc_path) cycd[e] = __rdtsc() - tc0;
      if (cert) {
        alive[e] = 0;
        ++c.st[1];
        drop_bits(c, e);
      } else {
        pending.push_back(e);
      }
    }
    if constexpr (HY) {  // the walker threads end here (their contexts are this lambda's)
      H->finish();
      for (auto& th : pool) th.join();
      pool.clear();
    }
    if (hprof && T > 1 && c.adaptive)
      fprintf(stderr, "het_trim: walker mode: %lld attachments the walkers gave up were tried by the sequential pass "
              "(one thread's verdict)\n", walk_recomp);
    if (prof2 && !HY) {
      dec_seq[qdec] += __rdtsc() - tq0;
      fprintf(stderr, "het_trim: walker mode by tenth of the order: sequential pass (wall) / static blocks (all threads), Mcycles:");
      for (int k = 0; k < 10; ++k) fprintf(stderr, " %.0f/%.0f", dec_seq[k] / 1e6, dec_stat[k].load() / 1e6);
      fprintf(stderr, "\n");
    }
    };  // (walker_mode)
    if (ooo || hyb) {
      // ---- v35: the out-of-order pass.  The certificate of e = ab reads only edges with both ends in N[a] n N[b]
      // (closed neighbourhoods in the input graph) and changes only e itself; so e and f = xy depend on each other iff
      // a, b, x, y are pairwise adjacent or equal (the relation is symmetric).  Every thread certifies whole edges
      // (static and dynamic part, as the single context does) on the one shared B / KB / Kany.  Positions are claimed in
      // the order, CH at a time; before an edge is certified, every earlier position that depends on it and is still in
      // flight on another thread must be done.  Then every edge sees exactly the states of the sequential pass, and
      // the decisions are those of one thread.  Kept edges of a value shared by several edges (a tie group) stay in B
      // until the group is done, and every later edge waits for that (the sequential pass moves them to KB when the
      // value drops); a kept edge with a value of its own goes to KB at once.  Bits are changed with atomic and / or
      // (another thread may change another bit of the same word); a certificate reads other bits of such words but
      // never depends on them.  (Each thread reads only its own context and local copies of the shared pointers: a
      // field of another thread's context shares cache lines with fields that thread writes all the time.)
      constexpr int CH = 8;
      struct alignas(64) TSlot {
        std::atomic<long long> cur{LLONG_MAX};  // the position this thread certifies; its positions below are done
        char pad0[56];
        long long rlo[2] = {0, 0}, rhi[2] = {0, 0};  // its last two claims (under the claim lock)
        int nr = 0;
        std::atomic<long long> rready[2] = {{-1}, {-1}};  // = rlo[r] once ea / eb of that claim are written
        int ea[2][16], eb[2][16];  // (CH <= 16) the ends of the claimed edges
        alignas(64) unsigned long long cyc_cert = 0, cyc_wait = 0, cyc_dep = 0, cyc_claim = 0;
        long long nwait = 0, ngwait = 0, ndep = 0;
        long long ring_hits = 0;  // (v45) positions whose static part came from the walkers' ring
      };
      static_assert(CH <= 16, "slot arrays");
      std::unique_ptr<TSlot[]> slots(new TSlot[T]);
      struct alignas(64) Grp {
        std::atomic<int> state{0};          // edges claimed and not done, + CLOSED once the next group has started
        std::atomic<long long> moved{-1};   // the last group id of this slot whose kept edges are in KB
        long long start = 0, end = 0;
      };
      // (v35: at most 2 * CH * T positions in flight, far fewer open groups.  v36: with affinity a handed edge can stay
      // in flight while the other threads claim ahead, up to AdaptPrefix::R / 2 positions; a group has 2+ positions)
      // (v37: the larger ring only with affinity, the pure pass's option; the hybrid and the pure pass without it keep
      // v35's bound, and do not pay for the bigger ring on small inputs)
      bool aff = false;  // (on this VM no faster: results/trim_v36.txt)
      if (ooo)
        if (const char* ha = std::getenv("HET_OOO_AFF")) aff = ha[0] != '0';
      int GR = 1024;
      if (aff)
        while (GR < (int)AdaptPrefix::R && GR < M / 2 + 2) GR <<= 1;
      std::unique_ptr<Grp[]> grp(new Grp[GR]);
      const int CLOSED = 1 << 30;
      struct alignas(64) ClaimState {  // (under the lock)
        std::atomic_flag lock = ATOMIC_FLAG_INIT;
        long long next_pos = 0, cur_gid = -1, cur_wait = -1, last_multi = -1, ngid = 0;
        long long end = 0;  // v37: claims stop here (M; the hybrid: the end of the segment)
      };
      std::unique_ptr<ClaimState> csp(new ClaimState());
      csp->end = M;
      std::unique_ptr<AdaptPrefix> app(new AdaptPrefix());
      app->min_tries = c.adapt_tries;
      app->ratio = c.adapt_ratio;
      // read-only values for the workers (copied into each worker's frame)
      struct View {
        const int *ord, *U, *V;
        uint8_t* alive;
        const uint64_t* gbits;
        TSlot* slots;
        Grp* grp;
        ClaimState* cs;
        AdaptPrefix* ap;
        long long M;
        int T, GR, CLOSED;
        bool adapt, prof;
        int jitter;  // (tests: HET_OOO_JITTER=k) random pauses at 1 in k of the points where threads interleave
        long long window;  // v36: positions in flight at most (AdaptPrefix::R / 2; tests: HET_OOO_WINDOW=k, small)
        // v37 (hybrid): the walkers' ring (done null: the pass alone) and the positions of the segment done so far
        const int8_t *scode, *satt;
        const int *sap, *sc2;
        const std::atomic<char>* done;
        long long RE;
        int BLK;
        std::atomic<long long>* segcnt;
      };
      int jitter = 0;
      if (const char* hj = std::getenv("HET_OOO_JITTER")) jitter = std::max(0, std::atoi(hj));
      long long window = AdaptPrefix::R / 2;
      if (const char* hw = std::getenv("HET_OOO_WINDOW")) window = std::max(64LL, std::min(window, std::atoll(hw)));
      std::atomic<long long> seg_cnt{0};
      const View view0{order.data(), uu.data(), vv.data(), alive, gbits.data(), slots.get(), grp.get(), csp.get(),
                       app.get(), (long long)M, T, GR, CLOSED, c.adaptive, hprof, jitter, window,
                       scode.data(), satt.data(), sap.data(), sc2.data(), hyb ? done.get() : nullptr, (long long)RE, BLK,
                       hyb ? &seg_cnt : nullptr};
      auto worker = [view0](int tid, C& x) {
        const View v = view0;
        TSlot& me = v.slots[tid];
        uint64_t rs = 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1);
        auto jit = [&]() {  // (tests) a random pause: a yield or a short spin
          if (!v.jitter) return;
          rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
          if (rs % (uint64_t)v.jitter) return;
          if ((rs >> 20) & 1) std::this_thread::yield();
          else for (int i = (int)((rs >> 32) & 4095); i > 0; --i) het_pause();
        };
        auto gstart = [&](long long p) -> bool { return p == 0 || ((v.gbits[(size_t)p >> 6] >> (p & 63)) & 1); };
        auto wordG = [&](int a, int y) -> bool {  // y's word holds a neighbour of a (necessary for ay to be an edge)
          const int k = y >> 6;
          if (k < x.vlo[a] || k >= x.vhi[a]) return false;
          if constexpr (C::packed) return x.word_pos(a, k) >= 0;
          return true;
        };
        // ay is an edge of the graph now (present in B or kept in KB).  Edges only leave this graph (a trimmed edge does
        // not come back; a kept one is set in KB before it leaves B), and the edges a certificate reads cannot change
        // while it runs: so an edge between the ends of e and f when either of them runs is one now.
        auto adjG = [&](int a, int y) -> bool {
          const int k = y >> 6;
          if (k < x.vlo[a] || k >= x.vhi[a]) return false;
          const long long p = x.word_pos(a, k);
          if (p < 0) return false;
          const long long o = x.rowb(a) + p;
          const word m = word(1) << (y & 63);
          const word bw = __atomic_load_n(&x.Bd[o], __ATOMIC_ACQUIRE);  // (B before KB: see to_kb)
          return (bw & m) || (__atomic_load_n(&x.KBd[o], __ATOMIC_ACQUIRE) & m);
        };
        auto depends = [&](int a, int b, int p, int q) -> bool {
          if (a == p) return b == q || adjG(b, q);
          if (a == q) return b == p || adjG(b, p);
          if (b == p) return adjG(a, q);
          if (b == q) return adjG(a, p);
          // (the word tests of all four pairs before any row search)
          return wordG(a, p) && wordG(b, p) && wordG(a, q) && wordG(b, q) && adjG(a, p) && adjG(b, p) && adjG(a, q) &&
                 adjG(b, q);
        };
        auto drop_shared = [&](int e) {
          const int a = v.U[e], b = v.V[e];
          __atomic_fetch_and(&x.Bd[x.word_idx(a, b >> 6)], ~(word(1) << (b & 63)), __ATOMIC_RELAXED);
          __atomic_fetch_and(&x.Bd[x.word_idx(b, a >> 6)], ~(word(1) << (a & 63)), __ATOMIC_RELAXED);
        };
        auto to_kb = [&](int e) {  // a kept edge leaves B for KB (set in KB first: it is in B | KB all the time)
          const int a = v.U[e], b = v.V[e];
          x.kb_set_atomic(x.word_idx(a, b >> 6), word(1) << (b & 63));
          x.kb_set_atomic(x.word_idx(b, a >> 6), word(1) << (a & 63));
          __atomic_fetch_or(&x.Kanyd[a >> 6], word(1) << (a & 63), __ATOMIC_RELAXED);
          __atomic_fetch_or(&x.Kanyd[b >> 6], word(1) << (b & 63), __ATOMIC_RELAXED);
          drop_shared(e);
        };
        auto move_group = [&](long long gid) {
          Grp& g = v.grp[gid % v.GR];
          for (long long p = g.start; p < g.end; ++p) {
            const int e = v.ord[p];
            if (v.alive[e]) to_kb(e);
          }
          g.moved.store(gid, std::memory_order_release);
        };
        struct PosInfo { long long p, gid, wait; int e, a, b; };
        vector<long long> to_move;
        auto do_moves = [&]() {
          for (long long g : to_move) move_group(g);
          to_move.clear();
        };
        ClaimState& cs = *v.cs;
        auto lock = [&]() {
          int spins = 0;
          while (cs.lock.test_and_set(std::memory_order_acquire)) {
            if (++spins > 64) std::this_thread::yield();
            else het_pause();
          }
        };
        auto unlock = [&]() { cs.lock.clear(std::memory_order_release); };
        // claim up to CH positions (first: this thread has nothing in flight; its cur is set before the lock is
        // released); snap: the other threads' last two claims at this moment (every earlier position still in flight
        // lies in them)
        auto claim = [&](PosInfo* buf, long long* snap, bool first) -> int {
          while (true) {
            lock();
            if (cs.next_pos >= cs.end) { unlock(); return 0; }
            if (!v.adapt || cs.next_pos - v.ap->pos.load(std::memory_order_acquire) < AdaptPrefix::R / 2) break;
            unlock();  // (the ring of AdaptPrefix is full: an early position is still in flight)
            v.ap->help();
            std::this_thread::yield();
          }
          const long long lo = cs.next_pos, hi = std::min<long long>(cs.end, lo + CH);
          cs.next_pos = hi;
          if (g_tenth) {
            const int d0 = (int)(lo * 10 / v.M), d1 = (int)(hi * 10 / v.M);
            if (d1 != d0 && d1 <= 10) g_tenth[d1] = __rdtsc();
          }
          for (long long p = lo; p < hi; ++p) {
            if (gstart(p)) {
              if (cs.cur_gid >= 0) {
                Grp& g = v.grp[cs.cur_gid % v.GR];
                g.end = p;
                if (g.state.fetch_or(v.CLOSED, std::memory_order_acq_rel) == 0) to_move.push_back(cs.cur_gid);
              }
              cs.cur_gid = -1;
              cs.cur_wait = cs.last_multi;
              if (p + 1 < v.M && !gstart(p + 1)) {  // a tie group
                cs.cur_gid = cs.ngid++;
                Grp& g = v.grp[cs.cur_gid % v.GR];
                g.start = p;
                g.end = v.M;
                g.state.store(0, std::memory_order_relaxed);
                cs.last_multi = cs.cur_gid;
              }
            }
            if (cs.cur_gid >= 0) v.grp[cs.cur_gid % v.GR].state.fetch_add(1, std::memory_order_relaxed);
            PosInfo& q = buf[p - lo];
            q.p = p;
            q.gid = cs.cur_gid;
            q.wait = cs.cur_wait;
          }
          const int r = me.nr & 1;
          me.rlo[r] = lo;
          me.rhi[r] = hi;
          ++me.nr;
          if (first) me.cur.store(lo, std::memory_order_release);
          for (int u = 0; u < v.T; ++u)
            for (int k = 0; k < 2; ++k) {
              snap[4 * u + 2 * k] = u == tid ? 0 : v.slots[u].rlo[k];
              snap[4 * u + 2 * k + 1] = u == tid ? 0 : v.slots[u].rhi[k];
            }
          unlock();
          jit();
          for (long long p = lo; p < hi; ++p) {
            PosInfo& q = buf[p - lo];
            q.e = v.ord[p];
            q.a = v.U[q.e];
            q.b = v.V[q.e];
            me.ea[r][p - lo] = q.a;
            me.eb[r][p - lo] = q.b;
          }
          me.rready[r].store(lo, std::memory_order_release);
          return (int)(hi - lo);
        };
        PosInfo buf[2][CH];
        vector<long long> snap[2] = {vector<long long>(4 * (size_t)v.T), vector<long long>(4 * (size_t)v.T)};
        int cnt[2] = {0, 0};
        struct Dep { int k, u; long long p; };
        vector<Dep> deps;
        int cb = 0;
        cnt[0] = claim(buf[0], snap[0].data(), true);
        do_moves();
        if (cnt[0] > 0) {
          cnt[1] = claim(buf[1], snap[1].data(), false);
          do_moves();
        }
        while (cnt[cb] > 0) {
          const PosInfo* cur = buf[cb];
          const int nc = cnt[cb];
          const PosInfo* nxt = buf[cb ^ 1];
          const int nn = cnt[cb ^ 1];
          // the edges of this chunk that depend on an earlier position of another thread's claims (as they were when
          // this chunk was claimed): their ends must be adjacent or equal to both ends of the edge.  Positions already
          // done are tested too (their thread's cur is read only for a dependency found).
          deps.clear();
          const unsigned long long td0 = v.prof ? __rdtsc() : 0;
          {
            // the word windows of both ends of every edge of the chunk (a neighbour of x lies in x's window)
            int wl[CH], wh[CH];
            for (int k = 0; k < nc; ++k) {
              wl[k] = std::max(x.vlo[cur[k].a], x.vlo[cur[k].b]);
              wh[k] = std::min(x.vhi[cur[k].a], x.vhi[cur[k].b]);
            }
            const long long* sn = snap[cb].data();
            const long long mlast = cur[nc - 1].p;
            for (int u = 0; u < v.T; ++u) {
              if (u == tid) continue;
              const TSlot& o = v.slots[u];
              const long long cu = o.cur.load(std::memory_order_acquire);  // o's positions below are done
              for (int r = 0; r < 2; ++r) {
                const long long lo = sn[4 * u + 2 * r], hi = std::min(sn[4 * u + 2 * r + 1], mlast);
                if (std::max(lo, cu) >= hi) continue;
                // the slot of o's claim that starts at lo (o keeps its claims until they are done)
                const int ro = (int)(lo == o.rlo[0] ? 0 : 1);
                const bool rd = o.rlo[ro] == lo && o.rready[ro].load(std::memory_order_acquire) == lo;
                for (long long p = std::max(lo, cu); p < hi; ++p) {
                  int fa, fb;
                  if (rd) { fa = o.ea[ro][p - lo]; fb = o.eb[ro][p - lo]; }
                  else { const int f = v.ord[p]; fa = v.U[f]; fb = v.V[f]; }
                  const int ka = fa >> 6, kb = fb >> 6;
                  for (int k = 0; k < nc; ++k) {
                    const PosInfo& q = cur[k];
                    if (q.p <= p) continue;
                    // quick test: with no end in common, both ends of f lie in the windows of both ends of q
                    const bool shared = fa == q.a || fa == q.b || fb == q.a || fb == q.b;
                    if (!shared && (ka < wl[k] || ka >= wh[k] || kb < wl[k] || kb >= wh[k])) continue;
                    if (depends(q.a, q.b, fa, fb)) deps.push_back({k, u, p});
                  }
                }
              }
            }
          }
          if (v.prof) { me.cyc_dep += __rdtsc() - td0; me.ndep += (long long)deps.size(); }
          jit();
          for (int k = 0; k < nc; ++k) {
            const PosInfo& q = cur[k];
            if (x.prefetch) {  // the edges 8 and 4 places ahead among this thread's claims: index entries, rows
              auto at = [&](int j) -> const PosInfo* {
                return j < nc ? &cur[j] : (j - nc < nn ? &nxt[j - nc] : nullptr);
              };
              if (const PosInfo* f = at(k + 8)) { x.pf_index(f->a); x.pf_index(f->b); x.pf_hint_entry(f->e); }
              if (const PosInfo* f = at(k + 4)) {
                x.pf_rows(f->a, f->b, x.Bd);
                x.pf_hint_index(f->e);
                x.pf_hint_row(f->e, f->a, f->b, x.Bd);
                if (tb(x.Kanyd, f->a) || tb(x.Kanyd, f->b)) x.pf_rows(f->a, f->b, x.KBd);
              }
            }
            const unsigned long long tw0 = v.prof ? __rdtsc() : 0;
            if (q.wait >= 0) {  // the kept edges of the last tie group before this edge's group must be in KB
              Grp& g = v.grp[q.wait % v.GR];
              if (g.moved.load(std::memory_order_acquire) < q.wait) {
                ++me.ngwait;
                while (g.moved.load(std::memory_order_acquire) < q.wait) std::this_thread::yield();
              }
            }
            // every earlier position on another thread that this edge depends on must be done
            for (const Dep& d : deps)
              if (d.k == k) {
                std::atomic<long long>& cu = v.slots[d.u].cur;
                if (cu.load(std::memory_order_acquire) <= d.p) {
                  ++me.nwait;
                  int spins = 0;
                  while (cu.load(std::memory_order_acquire) <= d.p) {
                    if (++spins > 256) std::this_thread::yield();
                    else het_pause();
                  }
                }
              }
            const unsigned long long tc0 = v.prof ? __rdtsc() : 0;
            if (v.prof) me.cyc_wait += tc0 - tw0;
            x.cur_pos = q.p;
            jit();
            const long long t0 = x.oac_try, k0 = x.oac_ok;
            bool cert;
            if (x.fixed && x.fixed[q.e]) cert = false;  // (v39: kept without a certificate)
            else if (v.done && (q.gid < 0 || gstart(q.p)) && v.done[q.p / v.BLK].load(std::memory_order_acquire)) {
              // v37 (hybrid): the static part from the walkers' ring.  It was computed on the edges at and after this
              // position, which is what this edge reads now: a later edge it depends on waits for it, and the kept
              // edges of earlier values are in KB (a value of its own or the first edge of a tie group: nothing of
              // its value is pending, as in the sequential pass, which uses the ring then too).  The walkers' give-up
              // verdict is replaced by one thread's, as in the sequential pass.
              const size_t rr = (size_t)q.p % (size_t)v.RE;
              int code = v.scode[rr];
              bool rec = false;
              ++me.ring_hits;
              if (v.adapt) {
                if (v.satt[rr] == 1) {
                  if (x.give_up()) code = C::S_UNKNOWN;
                  else { ++x.oac_try; if (code == C::S_OK) ++x.oac_ok; }
                } else if (v.satt[rr] == 2) {
                  if (!x.give_up()) rec = true;
                }
              }
              cert = x.local ? x.certify_dyn_l(q.e, code, v.sap[rr], v.sc2[rr], rec)
                             : x.certify_dyn(q.e, code, v.sap[rr], v.sc2[rr], rec);
            } else {
              cert = x.local ? x.certify_dyn_l(q.e, 0, -1, -1, true) : x.certify_dyn(q.e, 0, -1, -1, true);
            }
            jit();
            ++x.st[0];
            if (cert) {
              v.alive[q.e] = 0;
              ++x.st[1];
              drop_shared(q.e);
            } else if (q.gid < 0) {
              to_kb(q.e);
            }
            if (v.adapt) v.ap->complete(q.p, (int)(x.oac_try - t0), (int)(x.oac_ok - k0));
            if (q.gid >= 0 && v.grp[q.gid % v.GR].state.fetch_sub(1, std::memory_order_acq_rel) == v.CLOSED + 1)
              move_group(q.gid);
            if (v.prof) me.cyc_cert += __rdtsc() - tc0;
            jit();
            me.cur.store(k + 1 < nc ? cur[k + 1].p : (nn > 0 ? nxt[0].p : LLONG_MAX), std::memory_order_release);
          }
          if (v.adapt) v.ap->try_advance();
          if (v.segcnt) v.segcnt->fetch_add(nc, std::memory_order_acq_rel);  // (v37: the hybrid's end of segment)
          // the next claim becomes current; a new one is made
          cnt[cb] = 0;
          cb ^= 1;
          if (cnt[cb] > 0) {
            const unsigned long long tl0 = v.prof ? __rdtsc() : 0;
            cnt[cb ^ 1] = claim(buf[cb ^ 1], snap[cb ^ 1].data(), false);
            do_moves();
            if (v.prof) me.cyc_claim += __rdtsc() - tl0;
          }
        }
      };
      // ---- v36: affinity.  An edge that would wait for an earlier position in flight on another thread is handed to
      // that thread instead (to the owner of the latest such position): that thread certifies it after its own earlier
      // positions, and this thread goes on with the edges that do not depend on anything in flight.  A dense part of the
      // order (a cluster whose edges all depend on each other) then runs on one thread, in cache, without waits, and the
      // other thread runs ahead on the independent edges.  Every thread certifies its items (its own chunks and the
      // edges handed to it, a short sorted list under its own lock) in increasing position; a thread may receive an edge
      // only above the item it works on, and every wait is for an earlier position, so the earliest unfinished position
      // can always go on.  Waits read the per-position done flags (AdaptPrefix's ring, used for every run here), not a
      // thread's progress (a handed edge is done by another thread).  The dependencies of a chunk are tested against
      // the other threads' claims (as in v35) and the edges handed to the other threads; an edge handed away from this
      // chunk is tested against the later edges of the chunk at once (and those follow it when they depend on it).  The
      // decisions stay those of one thread.  HET_OOO_AFF=1|0 (default: off; on this 2-vCPU VM it removes the waits but
      // is no faster, results/trim_v36.txt).
      constexpr int HMAX = 24, DMAX = 6;
      struct HEnt { long long p, gid, wait; int e, a, b, nd; long long dp[DMAX]; };
      struct alignas(64) MBox {
        std::atomic_flag lock = ATOMIC_FLAG_INIT;
        long long cur = -1;   // the item this thread works on (a chunk's first position or an entry); entries go above
        bool closed = false;  // the thread has finished: it takes no more entries
        int nh = 0;
        HEnt h[HMAX];         // the handed edges, by position
        alignas(64) long long nhand = 0, nfail = 0, nent = 0, ncasc = 0, nwait = 0, ngwait = 0, ndep = 0;
        unsigned long long cyc_cert = 0, cyc_wait = 0, cyc_dep = 0, cyc_claim = 0;
      };
      std::unique_ptr<MBox[]> mbox(new MBox[T]);
      std::unique_ptr<std::atomic<int8_t>[]> own(aff ? new std::atomic<int8_t>[AdaptPrefix::R] : nullptr);
      if (aff)
        for (long long i = 0; i < AdaptPrefix::R; ++i) own[i].store(-1, std::memory_order_relaxed);
      struct AView { MBox* mb; std::atomic<int8_t>* own; };
      const AView aview0{mbox.get(), own.get()};
      auto worker_aff = [view0, aview0](int tid, C& x) {
        const View v = view0;
        const AView av = aview0;
        constexpr long long RM = AdaptPrefix::R - 1;
        TSlot& me = v.slots[tid];
        MBox& mm = av.mb[tid];
        uint64_t rs = 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1);
        auto jit = [&]() {
          if (!v.jitter) return;
          rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
          if (rs % (uint64_t)v.jitter) return;
          if ((rs >> 20) & 1) std::this_thread::yield();
          else for (int i = (int)((rs >> 32) & 4095); i > 0; --i) het_pause();
        };
        auto mlock = [](MBox& m) {
          int spins = 0;
          while (m.lock.test_and_set(std::memory_order_acquire)) {
            if (++spins > 64) std::this_thread::yield();
            else het_pause();
          }
        };
        auto munlock = [](MBox& m) { m.lock.clear(std::memory_order_release); };
        auto is_done = [&](long long p) -> bool {
          if (p < v.ap->pos.load(std::memory_order_acquire)) return true;
          return v.ap->rec[p & RM].load(std::memory_order_acquire) & 1;
        };
        auto gstart = [&](long long p) -> bool { return p == 0 || ((v.gbits[(size_t)p >> 6] >> (p & 63)) & 1); };
        auto wordG = [&](int a, int y) -> bool {
          const int k = y >> 6;
          if (k < x.vlo[a] || k >= x.vhi[a]) return false;
          if constexpr (C::packed) return x.word_pos(a, k) >= 0;
          return true;
        };
        auto adjG = [&](int a, int y) -> bool {
          const int k = y >> 6;
          if (k < x.vlo[a] || k >= x.vhi[a]) return false;
          const long long p = x.word_pos(a, k);
          if (p < 0) return false;
          const long long o = x.rowb(a) + p;
          const word m = word(1) << (y & 63);
          const word bw = __atomic_load_n(&x.Bd[o], __ATOMIC_ACQUIRE);
          return (bw & m) || (__atomic_load_n(&x.KBd[o], __ATOMIC_ACQUIRE) & m);
        };
        auto depends = [&](int a, int b, int p, int q) -> bool {
          if (a == p) return b == q || adjG(b, q);
          if (a == q) return b == p || adjG(b, p);
          if (b == p) return adjG(a, q);
          if (b == q) return adjG(a, p);
          return wordG(a, p) && wordG(b, p) && wordG(a, q) && wordG(b, q) && adjG(a, p) && adjG(b, p) && adjG(a, q) &&
                 adjG(b, q);
        };
        auto drop_shared = [&](int e) {
          const int a = v.U[e], b = v.V[e];
          __atomic_fetch_and(&x.Bd[x.word_idx(a, b >> 6)], ~(word(1) << (b & 63)), __ATOMIC_RELAXED);
          __atomic_fetch_and(&x.Bd[x.word_idx(b, a >> 6)], ~(word(1) << (a & 63)), __ATOMIC_RELAXED);
        };
        auto to_kb = [&](int e) {
          const int a = v.U[e], b = v.V[e];
          x.kb_set_atomic(x.word_idx(a, b >> 6), word(1) << (b & 63));
          x.kb_set_atomic(x.word_idx(b, a >> 6), word(1) << (a & 63));
          __atomic_fetch_or(&x.Kanyd[a >> 6], word(1) << (a & 63), __ATOMIC_RELAXED);
          __atomic_fetch_or(&x.Kanyd[b >> 6], word(1) << (b & 63), __ATOMIC_RELAXED);
          drop_shared(e);
        };
        auto move_group = [&](long long gid) {
          Grp& g = v.grp[gid % v.GR];
          for (long long p = g.start; p < g.end; ++p) {
            const int e = v.ord[p];
            if (v.alive[e]) to_kb(e);
          }
          g.moved.store(gid, std::memory_order_release);
        };
        struct PosInfo { long long p, gid, wait; int e, a, b; };
        vector<long long> to_move;
        auto do_moves = [&]() {
          for (long long g : to_move) move_group(g);
          to_move.clear();
        };
        ClaimState& cs = *v.cs;
        auto lock = [&]() {
          int spins = 0;
          while (cs.lock.test_and_set(std::memory_order_acquire)) {
            if (++spins > 64) std::this_thread::yield();
            else het_pause();
          }
        };
        auto unlock = [&]() { cs.lock.clear(std::memory_order_release); };
        // as v35's claim; the positions' owner is this thread.  -1: the ring of done flags is full (an early position
        // is still in flight, perhaps an edge handed to this thread: it must go on with its list rather than wait here)
        auto claim = [&](PosInfo* buf, long long* snap) -> int {
          lock();
          if (cs.next_pos >= v.M) { unlock(); return 0; }
          if (cs.next_pos - v.ap->pos.load(std::memory_order_acquire) >= v.window) { unlock(); return -1; }
          const long long lo = cs.next_pos, hi = std::min<long long>(v.M, lo + CH);
          cs.next_pos = hi;
          if (g_tenth) {
            const int d0 = (int)(lo * 10 / v.M), d1 = (int)(hi * 10 / v.M);
            if (d1 != d0 && d1 <= 10) g_tenth[d1] = __rdtsc();
          }
          for (long long p = lo; p < hi; ++p) {
            if (gstart(p)) {
              if (cs.cur_gid >= 0) {
                Grp& g = v.grp[cs.cur_gid % v.GR];
                g.end = p;
                if (g.state.fetch_or(v.CLOSED, std::memory_order_acq_rel) == 0) to_move.push_back(cs.cur_gid);
              }
              cs.cur_gid = -1;
              cs.cur_wait = cs.last_multi;
              if (p + 1 < v.M && !gstart(p + 1)) {
                cs.cur_gid = cs.ngid++;
                Grp& g = v.grp[cs.cur_gid % v.GR];
                g.start = p;
                g.end = v.M;
                g.state.store(0, std::memory_order_relaxed);
                cs.last_multi = cs.cur_gid;
              }
            }
            if (cs.cur_gid >= 0) v.grp[cs.cur_gid % v.GR].state.fetch_add(1, std::memory_order_relaxed);
            PosInfo& q = buf[p - lo];
            q.p = p;
            q.gid = cs.cur_gid;
            q.wait = cs.cur_wait;
            av.own[p & RM].store((int8_t)tid, std::memory_order_relaxed);
          }
          const int r = me.nr & 1;
          me.rlo[r] = lo;
          me.rhi[r] = hi;
          ++me.nr;
          for (int u = 0; u < v.T; ++u)
            for (int k = 0; k < 2; ++k) {
              snap[4 * u + 2 * k] = u == tid ? 0 : v.slots[u].rlo[k];
              snap[4 * u + 2 * k + 1] = u == tid ? 0 : v.slots[u].rhi[k];
            }
          unlock();
          jit();
          for (long long p = lo; p < hi; ++p) {
            PosInfo& q = buf[p - lo];
            q.e = v.ord[p];
            q.a = v.U[q.e];
            q.b = v.V[q.e];
            me.ea[r][p - lo] = q.a;
            me.eb[r][p - lo] = q.b;
          }
          me.rready[r].store(lo, std::memory_order_release);
          return (int)(hi - lo);
        };
        // certify one edge (this thread's own or handed to it) once its dependencies are done
        auto certify = [&](long long p, int e, long long gid, int kind) {
          if (g_trace) { g_trace[4 * p] = tid; g_trace[4 * p + 1] = g_seq.fetch_add(1); g_trace[4 * p + 3] = 4LL * e + kind; }
          const unsigned long long tc0 = v.prof ? __rdtsc() : 0;
          x.cur_pos = p;
          jit();
          const long long t0 = x.oac_try, k0 = x.oac_ok;
          const bool cert = (x.fixed && x.fixed[e]) ? false  // (v39: kept without a certificate)
                            : (x.local ? x.certify_dyn_l(e, 0, -1, -1, true) : x.certify_dyn(e, 0, -1, -1, true));
          jit();
          ++x.st[0];
          if (cert) {
            v.alive[e] = 0;
            ++x.st[1];
            drop_shared(e);
          } else if (gid < 0) {
            to_kb(e);
          }
          if (g_trace) g_trace[4 * p + 2] = g_seq.fetch_add(1);
          v.ap->complete(p, (int)(x.oac_try - t0), (int)(x.oac_ok - k0));
          if (gid >= 0 && v.grp[gid % v.GR].state.fetch_sub(1, std::memory_order_acq_rel) == v.CLOSED + 1)
            move_group(gid);
          if (v.prof) mm.cyc_cert += __rdtsc() - tc0;
          jit();
        };
        auto group_wait = [&](long long w) {
          if (w < 0) return;
          Grp& g = v.grp[w % v.GR];
          if (g.moved.load(std::memory_order_acquire) < w) {
            ++mm.ngwait;
            while (g.moved.load(std::memory_order_acquire) < w) std::this_thread::yield();
          }
        };
        auto wait_done = [&](long long p) {
          if (is_done(p)) return;
          ++mm.nwait;
          int spins = 0;
          while (!is_done(p)) {
            if (++spins > 256) std::this_thread::yield();
            else het_pause();
          }
        };
        // hand q (with its pending dependencies) to thread Y: only above the item Y works on
        auto hand = [&](int Y, const PosInfo& q, const long long* pd, int npd) -> bool {
          if (Y < 0 || Y >= v.T || Y == tid || npd > DMAX) return false;
          MBox& m = av.mb[Y];
          mlock(m);
          const bool ok = !m.closed && m.cur < q.p && m.nh < HMAX;
          if (ok) {
            int i = m.nh;
            while (i > 0 && m.h[i - 1].p > q.p) { m.h[i] = m.h[i - 1]; --i; }
            HEnt& h = m.h[i];
            h.p = q.p; h.gid = q.gid; h.wait = q.wait; h.e = q.e; h.a = q.a; h.b = q.b; h.nd = npd;
            for (int j = 0; j < npd; ++j) h.dp[j] = pd[j];
            __atomic_store_n(&m.nh, m.nh + 1, __ATOMIC_RELEASE);
            av.own[q.p & RM].store((int8_t)Y, std::memory_order_relaxed);
          }
          munlock(m);
          return ok;
        };
        PosInfo buf[2][CH];
        vector<long long> snap[2] = {vector<long long>(4 * (size_t)v.T), vector<long long>(4 * (size_t)v.T)};
        int cnt[2] = {0, 0};
        struct Dep { int k; long long p; };
        vector<Dep> deps;
        struct LEnt { long long p; int a, b; };
        vector<LEnt> lst;
        lst.reserve((size_t)HMAX * v.T);
        int cb = 0;
        bool exhausted = false;  // every position is claimed
        // fill the empty chunk slots, the older chunk current (a new claim comes after both); false: stalled
        auto refill = [&]() {
          if (exhausted) return;
          if (cnt[cb] == 0 && cnt[cb ^ 1] > 0) cb ^= 1;
          for (int k = 0; k < 2 && !exhausted; ++k) {
            const int sl = k == 0 ? cb : (cb ^ 1);
            if (cnt[sl] > 0) continue;
            const unsigned long long tl0 = v.prof ? __rdtsc() : 0;
            const int got = claim(buf[sl], snap[sl].data());
            do_moves();
            if (v.prof) mm.cyc_claim += __rdtsc() - tl0;
            if (got == 0) exhausted = true;
            if (got <= 0) return;
            cnt[sl] = got;
          }
        };
        while (true) {
          refill();
          // the next item: an edge handed to this thread below its current chunk, or the chunk
          mlock(mm);
          const bool ent = mm.nh > 0 && (cnt[cb] == 0 || mm.h[0].p < buf[cb][0].p);
          HEnt he;
          bool stalled = false;
          if (ent) {
            he = mm.h[0];  // (it stays in the list until it is done: the other threads test their chunks against it)
            mm.cur = he.p;
          } else if (cnt[cb] > 0) {
            mm.cur = buf[cb][0].p;
          } else if (exhausted) {
            mm.closed = true;
          } else {
            stalled = true;  // (nothing to do until the ring of done flags has room)
          }
          munlock(mm);
          if (stalled) {
            v.ap->help();
            std::this_thread::yield();
            continue;
          }
          if (ent) {
            ++mm.nent;
            const unsigned long long tw0 = v.prof ? __rdtsc() : 0;
            group_wait(he.wait);
            for (int j = 0; j < he.nd; ++j) wait_done(he.dp[j]);
            if (v.prof) mm.cyc_wait += __rdtsc() - tw0;
            certify(he.p, he.e, he.gid, 1);
            mlock(mm);
            for (int i = 1; i < mm.nh; ++i) mm.h[i - 1] = mm.h[i];  // (h[0] is he: entries come only above it)
            __atomic_store_n(&mm.nh, mm.nh - 1, __ATOMIC_RELEASE);
            munlock(mm);
            continue;
          }
          if (cnt[cb] == 0) break;
          const PosInfo* cur = buf[cb];
          const int nc = cnt[cb];
          const PosInfo* nxt = buf[cb ^ 1];
          const int nn = cnt[cb ^ 1];
          deps.clear();
          const unsigned long long td0 = v.prof ? __rdtsc() : 0;
          {
            int wl[CH], wh[CH];
            for (int k = 0; k < nc; ++k) {
              wl[k] = std::max(x.vlo[cur[k].a], x.vlo[cur[k].b]);
              wh[k] = std::min(x.vhi[cur[k].a], x.vhi[cur[k].b]);
            }
            const long long mlast = cur[nc - 1].p;
            auto test = [&](long long p, int fa, int fb) {
              const int ka = fa >> 6, kb = fb >> 6;
              for (int k = 0; k < nc; ++k) {
                const PosInfo& q = cur[k];
                if (q.p <= p) continue;
                const bool shared = fa == q.a || fa == q.b || fb == q.a || fb == q.b;
                if (!shared && (ka < wl[k] || ka >= wh[k] || kb < wl[k] || kb >= wh[k])) continue;
                if (depends(q.a, q.b, fa, fb)) deps.push_back({k, p});
              }
            };
            // the other threads' claims as they were when this chunk was claimed
            const long long* sn = snap[cb].data();
            const long long P0 = v.ap->pos.load(std::memory_order_acquire);  // positions below are done
            for (int u = 0; u < v.T; ++u) {
              if (u == tid) continue;
              const TSlot& o = v.slots[u];
              for (int r = 0; r < 2; ++r) {
                const long long lo = sn[4 * u + 2 * r], hi = std::min(sn[4 * u + 2 * r + 1], mlast);
                if (lo >= hi) continue;
                const int ro = (int)(lo == o.rlo[0] ? 0 : 1);
                const bool rd = o.rlo[ro] == lo && o.rready[ro].load(std::memory_order_acquire) == lo;
                for (long long p = std::max(lo, P0); p < hi; ++p) {
                  if (v.ap->rec[p & RM].load(std::memory_order_acquire) & 1) continue;
                  int fa, fb;
                  if (rd) { fa = o.ea[ro][p - lo]; fb = o.eb[ro][p - lo]; }
                  else { const int f = v.ord[p]; fa = v.U[f]; fb = v.V[f]; }
                  test(p, fa, fb);
                }
              }
            }
            // the edges handed to the other threads (handed before their chunks were done: every earlier position
            // still in flight is in a claim above or here)
            lst.clear();
            for (int u = 0; u < v.T; ++u) {
              if (u == tid) continue;
              MBox& m = av.mb[u];
              // (an empty list is skipped without its lock: an edge being handed to u right now is still in its
              // claimer's chunk, which is one of that thread's two claims in the snapshot above)
              if (__atomic_load_n(&m.nh, __ATOMIC_ACQUIRE) == 0) continue;
              mlock(m);
              for (int i = 0; i < m.nh && m.h[i].p < mlast; ++i) lst.push_back({m.h[i].p, m.h[i].a, m.h[i].b});
              munlock(m);
            }
            for (const LEnt& le : lst)
              if (!is_done(le.p)) test(le.p, le.a, le.b);
          }
          if (v.prof) { mm.cyc_dep += __rdtsc() - td0; mm.ndep += (long long)deps.size(); }
          jit();
          long long pend[64];
          for (int k = 0; k < nc; ++k) {
            const PosInfo& q = cur[k];
            if (x.prefetch) {
              auto at = [&](int j) -> const PosInfo* {
                return j < nc ? &cur[j] : (j - nc < nn ? &nxt[j - nc] : nullptr);
              };
              if (const PosInfo* f = at(k + 8)) { x.pf_index(f->a); x.pf_index(f->b); x.pf_hint_entry(f->e); }
              if (const PosInfo* f = at(k + 4)) {
                x.pf_rows(f->a, f->b, x.Bd);
                x.pf_hint_index(f->e);
                x.pf_hint_row(f->e, f->a, f->b, x.Bd);
                if (tb(x.Kanyd, f->a) || tb(x.Kanyd, f->b)) x.pf_rows(f->a, f->b, x.KBd);
              }
            }
            const unsigned long long tw0 = v.prof ? __rdtsc() : 0;
            group_wait(q.wait);
            // the dependencies of this edge still in flight
            int np = 0;
            long long latest = -1;
            for (const Dep& d : deps)
              if (d.k == k && !is_done(d.p)) {
                if (np < 64) pend[np] = d.p;
                ++np;
                latest = std::max(latest, d.p);
              }
            if (np > 0) {
              const int Y = av.own[latest & RM].load(std::memory_order_relaxed);
              if (hand(Y, q, pend, np)) {
                ++mm.nhand;
                // the later edges of this chunk that depend on it follow it (tested now: it left this thread's order)
                for (int k2 = k + 1; k2 < nc; ++k2) {
                  const PosInfo& q2 = cur[k2];
                  if (depends(q2.a, q2.b, q.a, q.b)) { deps.push_back({k2, q.p}); ++mm.ncasc; }
                }
                if (v.prof) mm.cyc_wait += __rdtsc() - tw0;
                continue;
              }
              ++mm.nfail;
              for (const Dep& d : deps)
                if (d.k == k) wait_done(d.p);
            }
            if (v.prof) mm.cyc_wait += __rdtsc() - tw0;
            certify(q.p, q.e, q.gid, np > 0 ? 2 : 0);
          }
          v.ap->try_advance();
          cnt[cb] = 0;
          cb ^= 1;
        }
      };
      // the other threads' contexts: like the main one, on its B / KB / Kany
      vector<std::unique_ptr<C>> ox;
      for (int t = 1; t < T; ++t) {
        ox.emplace_back(new C());
        C& x = *ox.back();
        x.n = c.n; x.M = c.M; x.GW = c.GW; x.qmask = c.qmask;
        x.max_link = c.max_link; x.max_events = c.max_events; x.max_cycle = c.max_cycle; x.max_tri = c.max_tri;
        x.adaptive = c.adaptive; x.exact_small_top = c.exact_small_top; x.exact_small_sub = c.exact_small_sub;
        x.local = c.local;
        x.adapt_tries = c.adapt_tries; x.adapt_ratio = c.adapt_ratio;
        x.prefetch = c.prefetch; x.fused_hint = c.fused_hint;
        x.pick_max = c.pick_max; x.acc_div = c.acc_div; x.cmax = c.cmax; x.npicks = c.npicks;
        x.eu = c.eu; x.ev = c.ev; x.ew = c.ew; x.Wt = c.Wt; x.ehint = c.ehint;
        x.dense_wt = c.dense_wt; x.rp = c.rp; x.rc = c.rc; x.rv = c.rv;
        x.ecc_order = c.ecc_order; x.vlo = c.vlo; x.vhi = c.vhi;
        x.knn = c.knn; x.KNN = c.KNN; x.deg0 = c.deg0;
        x.c0 = c.c0; x.coff = c.coff; x.cmask = c.cmask; x.crank = c.crank; x.pb = c.pb; x.rb0 = c.rb0; x.wcheck = c.wcheck;
        x.fixed = c.fixed;  // (v39)
        for (int i = 0; i < 40; ++i) x.hint[i] = -1;
        x.Cs.assign(c.GW, 0); x.vis.assign(c.GW, 0); x.fr.assign(c.GW, 0); x.nx.assign(c.GW, 0);
        x.ovl_idx.assign(n, -1);
        x.tjoin.assign(n, 0.0);
        x.tstamp.assign(n, 0);
        x.dbuf.assign(32, vector<word>(c.GW, 0));
        x.share(c);
        x.adapt_shared = c.adaptive ? app.get() : nullptr;
      }
      if (ooo) {
      c.adapt_shared = c.adaptive ? app.get() : nullptr;
      unsigned long long tenth[11] = {0};
      const bool prof2o = hprof && std::getenv("HET_PROF")[0] == '2';
      if (prof2o) { g_tenth = tenth; tenth[0] = __rdtsc(); }
      const char* trace_path = t_quiet ? nullptr : std::getenv("HET_OOO_TRACE");  // (v39: not in a cell's subproblem)
      vector<long long> trace_buf;
      if (trace_path) { trace_buf.assign(4 * (size_t)M, -1); g_trace = trace_buf.data(); g_seq.store(0); }
      if (aff) {
        for (int t = 1; t < T; ++t) pool.emplace_back([&, t]() { worker_aff(t, *ox[t - 1]); });
        worker_aff(0, c);
        for (auto& th : pool) th.join();
        pool.clear();
        if (trace_path) {
          if (FILE* f = std::fopen(trace_path, "wb")) { std::fwrite(trace_buf.data(), 8, trace_buf.size(), f); std::fclose(f); }
          g_trace = nullptr;
        }
      } else {
        for (int t = 1; t < T; ++t) pool.emplace_back([&, t]() { worker(t, *ox[t - 1]); });
        worker(0, c);
      }
      for (auto& th : pool) th.join();
      pool.clear();
      if (prof2o) {
        tenth[10] = __rdtsc();
        g_tenth = nullptr;
        fprintf(stderr, "het_trim: out-of-order pass by tenth of the order (claims), Mcycles:");
        for (int k = 0; k < 10; ++k) fprintf(stderr, " %.0f", (tenth[k + 1] - tenth[k]) / 1e6);
        fprintf(stderr, "\n");
      }
      c.adapt_shared = nullptr;
      } else {
        // ---- v37: the hybrid.  walker_mode runs the order; at every segment boundary it asks hy.next for the mode of
        // the next segment and runs an out-of-order segment [lo, hi) through hy.o_seg: the pass starts at lo (claims
        // up to hi, no tie group open, the adaptive counts of [0, lo) from the sequential pass), the walker threads
        // leave the walkers for it, thread 0 certifies too and then waits until every position of the segment is
        // done; the kept edges of the segment's last tie group go to KB and the counts of [0, hi) back to the
        // sequential pass.  Segments end at value boundaries (the first edge of a value), so no tie group spans two.
        HybIf hy;
        auto gbound = [&](long long t) -> long long {  // the first value boundary at or after t
          if (t <= 0) return 0;
          if (t >= M) return M;
          while (t < M && !((gbits[(size_t)t >> 6] >> (t & 63)) & 1)) ++t;
          return t;
        };
        std::string hseq;  // HET_HYB_SEQ: one mode per segment
        if (const char* hs = std::getenv("HET_HYB_SEQ")) hseq = hs;
        double hat = -1;  // HET_HYB_AT: walkers before hat * M, the pass after
        if (const char* ha = std::getenv("HET_HYB_AT")) hat = std::atof(ha);
        vector<long long> hb;  // segment boundaries of the schedule
        if (!hseq.empty()) {
          const int K = (int)hseq.size();
          for (int k = 0; k <= K; ++k) hb.push_back(gbound((long long)((double)M * k / K)));
        }
        // per segment: mode, positions, cycles (thread 0's clock), the walkers' idle cycles (no block to claim: the
        // ring is full or every block is done), the sequential pass's cycles stalled on blocks (computing one itself
        // or waiting for a walker's)
        struct SegLog { int mode; long long lo, hi; unsigned long long cyc, idle, stall; };
        vector<SegLog> hlog;
        std::unique_ptr<std::atomic<unsigned long long>[]> widle(new std::atomic<unsigned long long>[T]);
        for (int t = 0; t < T; ++t) widle[t].store(0, std::memory_order_relaxed);
        auto idle_now = [&]() {
          unsigned long long x = 0;
          for (int t = 1; t < T; ++t) x += widle[t].load(std::memory_order_relaxed);
          return x;
        };
        unsigned long long hseg_t = __rdtsc(), hseg_idle = 0, hseg_stall = 0;
        long long hseg_lo = 0;
        int hseg_mode = 0;
        auto hrecord = [&](long long i) {  // the segment that ends at i
          const unsigned long long t = __rdtsc(), id = idle_now(), sl = cyc_steal + cyc_wait;
          if (i > hseg_lo) hlog.push_back({hseg_mode, hseg_lo, i, t - hseg_t, id - hseg_idle, sl - hseg_stall});
          hseg_t = t;
          hseg_idle = id;
          hseg_stall = sl;
          hseg_lo = i;
        };
        // the automatic policy (HET_HYB=1).  The order is cut into about 64 segments.  Walker mode runs while the
        // walkers are needed; once the sequential pass is the wall (it no longer waits for blocks, or the walkers idle:
        // ring full or every block done), one segment is run out of order as a probe and its cycles per position
        // (counted from when the walker threads have joined it) are compared with the walker segment just before.  If
        // the probe is no slower, the rest of the order runs out of order (the walkers' ring still holds the static
        // parts ahead); else walker mode goes on and the next probe waits 2, 4, 8 ... segments (4x longer after a probe
        // at least 1.5 times slower).
        long long hpol_len = std::max<long long>(M / 64, 4LL * BLK * T);
        const bool hpol_stall = M >= 400000;  // (small inputs: the walker's block would delay the probe too much)
        bool hpol_idle_seen = false;
        int hpol_phase = 0, hpol_rej = 0;  // 0 walkers, 1 probe, 2 out of order to the end
        long long hpol_nextp = 0, hpol_seg = 0;
        double hpol_wcpp = 0;
        bool hpol_early = false;  // the probe under way is the early one of a sparse graph
        int hpol_pseg = 0;        // its segments so far
        // v38 (opt-in, HET_HYB_PASSFIRST=1): a sparse graph starts in the pass (phase 3: three segments), then probes
        // walker mode (phase 4: two segments, the walkers made at its start; judged on the second); kept if its cycles
        // per position are at most hpol_wtheta times the pass's (the last pass segment's times its trend), else the pass
        // to the end (walkers freed).  Not the default: making the walkers costs about 3% of the run at 10^5 points
        // (their first segment is 4-8x a normal one), and the probe's ratio did not tell the inputs apart.
        const bool hpol_lazy = sparse && hb.empty() && hat < 0 && std::getenv("HET_HYB_PASSFIRST") &&
                               std::getenv("HET_HYB_PASSFIRST")[0] == '1';  // (v38: opt-in; results/sparse_v38.txt)
        double hpol_wtheta = 0.95;
        if (const char* hw = std::getenv("HET_HYB_WTHETA")) hpol_wtheta = std::atof(hw);  // (measurements)
        vector<double> hpol_oh;  // cycles per position of the pass's first segments
        double hpol_oref = 0, hpol_wr = -1;
        vector<double> hpol_wh;  // cycles per position of the walker segments so far
        long long hpol_probes = 0;
        double hpol_lastr = 0;
        std::unique_ptr<std::atomic<unsigned long long>[]> hjoin_t(new std::atomic<unsigned long long>[T]);
        std::unique_ptr<std::atomic<long long>[]> hjoin_c(new std::atomic<long long>[T]);
        std::unique_ptr<std::atomic<long long>[]> hjoin_ep(new std::atomic<long long>[T]);
        for (int t = 0; t < T; ++t) { hjoin_t[t].store(0); hjoin_c[t].store(0); hjoin_ep[t].store(-1); }
        double hseg_ocpp = -1;  // (o_seg) cycles per position of the last segment after every thread had joined
        double hseg_ring = 0;   // (v45, o_seg) the share of its positions that took the static part from the ring
        long long hseg_ring_base = 0;
        // v45: the probe takes the static parts from the walkers' ring, as the pass will for the R positions the ring still
        // holds; beyond them the pass computes them (S per position, the walkers' median over the last three segments, over
        // the T threads).  With the probe's cost per position o and the ring's share f of its positions, the pass costs
        // d = o - (1 - f) S / T per position on the ring and d + S / T after it, so over the L positions left it is judged
        // by d + max(0, 1 - R / L) S / T (v44: o) against v44's walker cost and bounds (1.1; 1.05 for the early probe of a
        // sparse graph).  A probe in the middle of a dense cloud, its static parts all from the ring, no longer passes as
        // a cheap pass (v44 switched the dense cube 3x10^4 to the pass at 22% now and then: 1.15-1.3x).  HET_HYB_V44=1: v44.
        const bool hpol_v45 = !(std::getenv("HET_HYB_V44") && std::getenv("HET_HYB_V44")[0] == '1');
        double hpol_theta = 1.1;
        if (const char* ht = std::getenv("HET_HYB_THETA")) hpol_theta = std::atof(ht);
        vector<double> hpol_sh;  // the walkers' static cycles per position, per walker segment
        unsigned long long hpol_st_c0 = 0;
        long long hpol_st_p0 = 0;
        double hpol_sref = 0;
        if (hpol_lazy) hpol_phase = 3;
        const bool hfree_all = std::getenv("HET_HYB_FREE") && std::getenv("HET_HYB_FREE")[0] == '1';
        hy.next = [&](long long i) -> std::pair<int, long long> {
          hrecord(i);
          std::pair<int, long long> d{0, M};
          if (hb.empty() && hat < 0) {
            const SegLog* g = hlog.empty() ? nullptr : &hlog.back();
            ++hpol_seg;
            if (hpol_phase == 3) {  // (v38) the pass first
              if (g && g->mode == 1 && g->hi > g->lo) hpol_oh.push_back((double)g->cyc / (double)(g->hi - g->lo));
              if ((int)hpol_oh.size() >= 3 && i + 3 * hpol_len <= M) {
                const size_t no = hpol_oh.size();
                const double tr = std::min(1.4, std::max(1.0, std::sqrt(hpol_oh[no - 1] / std::max(1e-9, hpol_oh[no - 3]))));
                hpol_oref = hpol_oh[no - 1] * tr * tr;  // (the probe's second segment is two segments later)
                hpol_phase = 4;
                hpol_pseg = 0;
                ++hpol_probes;
                d = {0, gbound(i + hpol_len)};
              } else if ((int)hpol_oh.size() >= 3) {
                hpol_phase = 2;  // (too close to the end for a probe)
                d = {1, M};
              } else d = {1, gbound(i + hpol_len)};
            } else if (hpol_phase == 4) {  // (v38) the walker probe
              ++hpol_pseg;
              if (hpol_pseg == 1) d = {0, gbound(i + hpol_len)};  // (its first segment makes the walkers, fills the ring)
              else {
                hpol_wr = (g && g->hi > g->lo) ? ((double)g->cyc / (double)(g->hi - g->lo)) / std::max(1e-9, hpol_oref) : 9.0;
                if (hpol_wr <= hpol_wtheta) {
                  hpol_phase = 0;  // walkers kept: v37's policy from here (no early probe of the pass)
                  hpol_seg = 1000000;
                  hpol_nextp = 0;
                  d = {0, gbound(i + hpol_len)};
                } else {
                  ++hpol_rej;
                  hpol_phase = 5;  // the pass to the end; the walkers freed after one segment of it
                  hy.free_walkers = true;
                  d = {1, gbound(i + hpol_len)};
                }
              }
            } else if (hpol_phase == 5) {
              hpol_phase = 2;
              d = {1, M};
            } else if (hpol_phase == 0) {
              bool trig = false;
              if (g && g->mode == 0 && g->hi > g->lo) {
                // the walker cost expected for the next segment: the last one's, times its trend over the two before
                // (the cost per position rises along the order; clamped to [1, 1.4] per segment against noise)
                hpol_wh.push_back((double)g->cyc / (double)(g->hi - g->lo));
                const size_t nw = hpol_wh.size();
                double tr = 1.0;
                if (nw >= 3) tr = std::sqrt(hpol_wh[nw - 1] / std::max(1e-9, hpol_wh[nw - 3]));
                hpol_wcpp = hpol_wh[nw - 1] * std::min(1.4, std::max(1.0, tr));
                {  // (v45) the walkers' static cost per position in this segment
                  const unsigned long long sc = hy.st_cyc.load(std::memory_order_relaxed);
                  const long long sp = hy.st_pos.load(std::memory_order_relaxed);
                  if (sp > hpol_st_p0) hpol_sh.push_back((double)(sc - hpol_st_c0) / (double)(sp - hpol_st_p0));
                  hpol_st_c0 = sc;
                  hpol_st_p0 = sp;
                }
                if (hpol_v45 && !hpol_sh.empty()) {  // (the median of the last three)
                  const size_t k = hpol_sh.size();
                  hpol_sref = k < 3 ? hpol_sh.back()
                                    : std::max(std::min(hpol_sh[k - 1], hpol_sh[k - 2]),
                                               std::min(std::max(hpol_sh[k - 1], hpol_sh[k - 2]), hpol_sh[k - 3]));
                }
                const double stall = (double)g->stall / (double)std::max(1ULL, g->cyc);
                const double idl = (double)g->idle / ((double)std::max(1ULL, g->cyc) * (T - 1));
                const bool idle_on = idl >= 0.5;
                // a sparse graph with 400000+ edges also probes early (after three walker segments, two segments
                // long): the pass, v35's choice there, can be the faster mode from the start
                hpol_early = sparse && hpol_stall && hpol_seg == 4;
                trig = (hpol_stall && stall < 0.05) || hpol_early || idle_on;
                // the walkers' first idle segment: the ring holds the static parts ahead (all of them when it covers
                // the order), a new regime for the pass: probe then whatever the backoff
                if (idle_on && !hpol_idle_seen) { hpol_idle_seen = true; hpol_nextp = std::min(hpol_nextp, hpol_seg); }
              }
              if (trig && hpol_seg >= hpol_nextp && i + 2 * hpol_len <= M) {
                hpol_phase = 1;
                hpol_pseg = 0;
                ++hpol_probes;
                d = {1, gbound(i + hpol_len)};
              } else d = {0, gbound(i + hpol_len)};
            } else if (hpol_phase == 1) {
              ++hpol_pseg;
              // (the walker threads joined too late, or the early probe's first segment: once more)
              if (hseg_ocpp < 0 || (hpol_early && hpol_pseg == 1)) d = {1, gbound(i + hpol_len)};
              else {
                double oc = hseg_ocpp;
                if (hpol_v45) {
                  const double sT = hpol_sref / T;
                  const double dd = std::max(0.0, hseg_ocpp - (1.0 - hseg_ring) * sT);
                  const long long L = std::max(1LL, (long long)M - i);
                  const long long fr = hy.claim ? (long long)hy.claim->load(std::memory_order_relaxed) * hy.blk : i;
                  const long long R = std::max(0LL, std::min(L, fr - i));
                  oc = dd + (1.0 - (double)R / (double)L) * sT;
                }
                hpol_lastr = oc / std::max(1e-9, hpol_wcpp);
                // A first out-of-order segment after walker segments runs 10-20% slower than the next ones (caches,
                // the walker thread's join): a probe of one segment is accepted up to 1.1.  The early probe of a
                // sparse graph is judged on its second segment and keeps the pass up to 1.05 (v35's choice there,
                // with no copies of B; the pass is the faster mode in the tail anyway).
                if (hpol_lastr <= (hpol_early ? 1.05 : hpol_theta)) {
                  hpol_phase = 2;
                  d = {1, M};
                } else {
                  ++hpol_rej;
                  hpol_nextp = hpol_seg + ((hpol_lastr < 1.5 ? 2LL : 8LL) << std::min(hpol_rej - 1, 10));
                  hpol_phase = 0;
                  hpol_early = false;
                  d = {0, gbound(i + hpol_len)};
                }
              }
            } else d = {1, M};
          } else if (!hb.empty()) {
            int k = 0;
            while (k + 1 < (int)hb.size() && hb[k + 1] <= i) ++k;
            d = {hseq[(size_t)std::min<int>(k, (int)hseq.size() - 1)] == 'O' ? 1 : 0, hb[(size_t)k + 1]};
          } else if (hat >= 0) {
            const long long at = gbound((long long)(hat * (double)M));
            d = i < at ? std::pair<int, long long>{0, at} : std::pair<int, long long>{1, M};
          }
          if (d.second <= i) d.second = M;
          if (hfree_all && d.first == 1) hy.free_walkers = true;  // (tests: free the walkers at every pass segment)
          hseg_mode = d.first;
          return d;
        };
        hy.lazy = hpol_lazy || (std::getenv("HET_HYB_LAZY") && std::getenv("HET_HYB_LAZY")[0] == '1');
        hy.o_all_joined = [&]() {
          const long long ep = hy.state.load(std::memory_order_acquire) >> 2;
          for (int t = 1; t < T; ++t)
            if (hjoin_ep[t].load(std::memory_order_acquire) != ep) return false;
          return true;
        };
        hy.o_work = [&](int t) {
          hjoin_t[t].store(__rdtsc(), std::memory_order_relaxed);
          hjoin_c[t].store(seg_cnt.load(std::memory_order_acquire), std::memory_order_relaxed);
          hjoin_ep[t].store(hy.state.load(std::memory_order_acquire) >> 2, std::memory_order_release);
          worker(t, *ox[t - 1]);
        };
        hy.idle = [&](int t) {  // (the policy reads the walkers' idle cycles; a short sleep: a spinning walker would
          // slow the sequential pass where the two share a core)
          const unsigned long long t0 = __rdtsc();
          std::this_thread::sleep_for(std::chrono::microseconds(30));
          widle[t].fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        };
        auto cslock = [&]() {
          int spins = 0;
          while (csp->lock.test_and_set(std::memory_order_acquire)) {
            if (++spins > 64) std::this_thread::yield();
            else het_pause();
          }
        };
        auto csunlock = [&]() { csp->lock.clear(std::memory_order_release); };
        long long hyb_oseg = 0, hyb_opos = 0;
        hy.o_seg = [&](long long lo, long long hi) {
          ++hyb_oseg;
          hyb_opos += hi - lo;
          // the state of the pass for [lo, hi), made visible by the claim lock before the claims are (a thread still
          // in the previous segment's worker only claims from here once next_pos / end are set)
          seg_cnt.store(0, std::memory_order_relaxed);
          if (c.adaptive) {
            app->pos.store(lo, std::memory_order_relaxed);
            app->tries.store(c.oac_try, std::memory_order_relaxed);
            app->oks.store(c.oac_ok, std::memory_order_relaxed);
          }
          c.adapt_shared = c.adaptive ? app.get() : nullptr;
          cslock();
          csp->cur_gid = -1;
          csp->cur_wait = -1;
          csp->last_multi = -1;
          csp->next_pos = lo;
          csp->end = hi;
          csunlock();
          const long long ep = (hy.state.load(std::memory_order_relaxed) >> 2) + 1;
          hy.state.store(ep * 4 + 1, std::memory_order_release);
          const unsigned long long ts0 = __rdtsc();
          worker(0, c);
          {
            int spins = 0;
            while (seg_cnt.load(std::memory_order_acquire) < hi - lo) {
              if (++spins > 256) std::this_thread::yield();
              else het_pause();
            }
          }
          {  // cycles per position from the time every thread had joined (-1: joined after half the segment)
            const unsigned long long ts1 = __rdtsc();
            unsigned long long tj = ts0;
            long long cj = 0;
            bool all = true;
            for (int t = 1; t < T; ++t) {
              if (hjoin_ep[t].load(std::memory_order_acquire) != ep) { all = false; break; }
              tj = std::max(tj, hjoin_t[t].load(std::memory_order_relaxed));
              cj = std::max(cj, hjoin_c[t].load(std::memory_order_relaxed));
            }
            const long long left = (hi - lo) - cj;
            hseg_ocpp = (all && 2 * left >= hi - lo && ts1 > tj) ? (double)(ts1 - tj) / (double)left : -1.0;
            long long rh = 0;
            for (int t = 0; t < T; ++t) rh += slots[t].ring_hits;
            hseg_ring = std::min(1.0, (double)(rh - hseg_ring_base) / (double)std::max(1LL, hi - lo));
            hseg_ring_base = rh;
          }
          // the segment's last tie group (never closed by a claim): every position is done, its kept edges to KB
          cslock();
          if (csp->cur_gid >= 0) {
            Grp& g = grp[csp->cur_gid % GR];
            g.end = hi;
            g.state.fetch_or(CLOSED, std::memory_order_acq_rel);
            for (long long p = g.start; p < hi; ++p) {
              const int e = order[p];
              if (!alive[e]) continue;
              const int a = uu[e], b = vv[e];
              c.kb_set(c.word_idx(a, b >> 6), word(1) << (b & 63));
              c.kb_set(c.word_idx(b, a >> 6), word(1) << (a & 63));
              c.Kany[a >> 6] |= word(1) << (a & 63);
              c.Kany[b >> 6] |= word(1) << (b & 63);
              drop_bits(c, e);
            }
            g.moved.store(csp->cur_gid, std::memory_order_release);
            csp->cur_gid = -1;
          }
          csunlock();
          if (c.adaptive) {  // the counts of [0, hi) for the sequential pass
            app->help();
            c.oac_try = app->tries.load(std::memory_order_relaxed);
            c.oac_ok = app->oks.load(std::memory_order_relaxed);
          }
          c.adapt_shared = nullptr;
        };
        hy.resume_w = [&]() {
          hy.state.store(((hy.state.load(std::memory_order_relaxed) >> 2) + 1) * 4, std::memory_order_release);
        };
        walker_mode(&hy);
        hrecord(M);
        if (std::getenv("HET_HYB_LOG")) {  // (v38: the segment log without HET_PROF's per-edge timing)
          fprintf(stderr, "het_trim: hybrid log (mode lo-hi kcycles/position):");
          for (const SegLog& g : hlog)
            fprintf(stderr, " %c%lld:%.3f", g.mode ? 'O' : 'W', g.lo, (double)g.cyc / 1e3 / std::max(1LL, g.hi - g.lo));
          fprintf(stderr, "\n");
        }
        if (hprof) {
          unsigned long long tw = 0, to = 0;
          long long nw = 0, no = 0;
          for (const SegLog& g : hlog) {
            if (g.mode) { to += g.cyc; no += g.hi - g.lo; }
            else { tw += g.cyc; nw += g.hi - g.lo; }
          }
          fprintf(stderr, "het_trim: hybrid: %zu segments, walkers %lld positions %.1f Mcycles, out-of-order %lld positions "
                  "(%lld segments) %.1f Mcycles; policy: %lld probes, %d rejected, last ratio %.2f, %s%s\n", hlog.size(), nw,
                  tw / 1e6, no, hyb_oseg, to / 1e6, hpol_probes, hpol_rej, hpol_lastr,
                  (hb.empty() && hat < 0) ? (hpol_phase == 2 ? "switched" : "walkers to the end") : "schedule",
                  hpol_lazy ? (hpol_wr < 0 ? ", pass first (no walker probe)"
                                           : (hpol_wr <= hpol_wtheta ? ", pass first, walkers kept" : ", pass first, walkers rejected"))
                            : "");
          if (hpol_lazy && hpol_wr >= 0) fprintf(stderr, "het_trim: hybrid: walker probe ratio %.3f (walkers / pass)\n", hpol_wr);
          if (std::getenv("HET_PROF")[0] == '2') {
            fprintf(stderr, "het_trim: hybrid segments (mode lo-hi Mcycles / walkers idle / sequential pass on blocks):");
            for (const SegLog& g : hlog)
              fprintf(stderr, " %c%lld-%lld:%.3f/%.3f/%.3f", g.mode ? 'O' : 'W', g.lo, g.hi, g.cyc / 1e6, g.idle / 1e6,
                      g.stall / 1e6);
            fprintf(stderr, "\n");
          }
        }
      }
      for (auto& xp : ox) {
        for (int k = 0; k < 9; ++k) c.st[k] += xp->st[k];
        c.fz_try += xp->fz_try;
        c.fz_hit += xp->fz_hit;
        c.fh_try += xp->fh_try;
        c.fh_hit += xp->fh_hit;
      }
      for (int t = 0; t < T; ++t) {
        oo_cert += slots[t].cyc_cert + mbox[t].cyc_cert;
        oo_wait += slots[t].cyc_wait + mbox[t].cyc_wait;
        oo_nwait += slots[t].nwait + mbox[t].nwait;
        oo_ngwait += slots[t].ngwait + mbox[t].ngwait;
        oo_dep += slots[t].cyc_dep + mbox[t].cyc_dep;
        oo_claim += slots[t].cyc_claim + mbox[t].cyc_claim;
        oo_ndep += slots[t].ndep + mbox[t].ndep;
        oo_hand += mbox[t].nhand;
        oo_hfail += mbox[t].nfail;
        oo_casc += mbox[t].ncasc;
      }
      oo_aff = aff;
      oo_groups = csp->ngid;
      oo_slow = app->slow.load();
    } else walker_mode((NoHyb*)nullptr);
    const double T5 = het_now();
    if (t_quiet) {  // (v48, HET_PROF: the cells' subproblems by phase)
      g_cph[0] += (long long)((T1 - T0) * 1e9); g_cph[1] += (long long)((T2 - T1) * 1e9);
      g_cph[2] += (long long)((T4 - T2) * 1e9); g_cph[3] += (long long)((T5 - T4) * 1e9);
    }
    if (hprof) het_mem_print("after main loop:");
    if (cyc_path)
      if (FILE* f = std::fopen(cyc_path, "wb")) { std::fwrite(cycd.data(), 8, cycd.size(), f); std::fclose(f); }
    for (auto& th : pool) th.join();
    if (hprof)
      fprintf(stderr, "het_trim: n %d M %d threads %d (setup %d) | sort+relabel %.4f weights %.4f bitsets+knn %.4f - %.4f main %.4f join %.4f | total %.4fs\n",
              n, M, T, ST, T1 - T0, T2 - T1, T3 - T2, T4 - T3, T5 - T4, het_now() - T5, het_now() - T0);
    if (hprof)
      fprintf(stderr, "het_trim: fused cone test (sequential context) %lld tries, %lld apexes, of a hint (v43) %lld tries, "
              "%lld apexes; hints in the list %lld tries, %lld apexes; first nearest neighbour of a %lld tries, %lld apexes\n",
              c.fz_try, c.fz_hit, c.fh_try, c.fh_hit, c.hz_try, c.hz_hit, c.nz_try, c.nz_hit);
    if (hprof && ooo) {
      const double tot = (double)std::max(1ULL, oo_cert + oo_wait + oo_dep + oo_claim);
      fprintf(stderr, "het_trim: out-of-order pass, %d threads: certificates %.1f%%, waiting %.1f%%, dependency tests "
              "%.1f%%, claims %.1f%% of %.2e cycles; %lld dependencies found, %lld waits for one, %lld waits for a tie "
              "group (%lld tie groups); %lld adaptive verdicts needed the in-flight positions\n", T, 100.0 * oo_cert / tot,
              100.0 * oo_wait / tot, 100.0 * oo_dep / tot, 100.0 * oo_claim / tot, tot, oo_ndep, oo_nwait, oo_ngwait,
              oo_groups, oo_slow);
      if (oo_aff)
        fprintf(stderr, "het_trim: affinity: %lld edges handed to another thread (%lld following one handed from their "
                "chunk), %lld waited instead (the other thread's list full or passed)\n", oo_hand, oo_casc, oo_hfail);
    }
    if (hprof && T > 1 && !ooo) {
      const double tot = (double)std::max(1ULL, cyc_cert + cyc_steal + cyc_wait);
      fprintf(stderr, "het_trim: sequential pass: certificates %.1f%%, static blocks of its own %.1f%% (%lld of %d), "
              "waiting %.1f%% of %.2e cycles\n", 100.0 * cyc_cert / tot, 100.0 * cyc_steal / tot, steal_blocks, NB,
              100.0 * cyc_wait / tot, tot);
    }
    if (stats_out)
      for (int k = 0; k < 9; ++k) stats_out[k] = c.st[k];
  #ifdef HET_STATS
    {
      const double L = (double)std::max(1LL, c.z_cnt), O = (double)std::max(1LL, c.z_oac);
      fprintf(stderr, "het stats links (sequential context): %lld, members %.2f, word range %.2f, words stored in both "
              "rows %.2f, degree %.2f; %.1f cycles per link\n", c.z_cnt, c.z_cs / L, c.z_words / L, c.z_ovl / L,
              c.z_deg / 2.0 / L, c.z_cyw / L);
      fprintf(stderr, "het stats dynamic part: %lld calls, words %.2f, members %.2f\n", c.z_oac, c.z_oacw / O, c.z_oacm / O);
    }
  #endif
    return 0;
  };
  return use_packed ? finish(TypeTag<Ctx<true>>{}) : finish(TypeTag<Ctx<false>>{});
}

extern "C" int het_trim2(int n, int M, const int* u, const int* v, const double* w, int qmask,
                         const int* limits, int threads, uint8_t* keep_out, long long* stats_out) {
  return het_trim_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, nullptr, nullptr);
}
// v39: as het_trim2, and fixed[e] != 0 keeps edge e without a certificate (it stays in the links of the others): a
// region's subproblem certifies only the edges it owns
extern "C" int het_trim3(int n, int M, const int* u, const int* v, const double* w, int qmask,
                         const int* limits, int threads, uint8_t* keep_out, long long* stats_out, const uint8_t* fixed) {
  return het_trim_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, fixed, nullptr);
}
// v42: as het_trim3, and hint[e] (a vertex label, or -1) is the first apex candidate of edge e's certificate (e.g. the
// point nearest the middle of its ends: het_mid_hints).  Any hint is safe: a candidate is used only if it is an apex
extern "C" int het_trim4(int n, int M, const int* u, const int* v, const double* w, int qmask,
                         const int* limits, int threads, uint8_t* keep_out, long long* stats_out, const uint8_t* fixed,
                         const int* hint) {
  return het_trim_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, fixed, hint);
}
// ---- v39: trimming cell by cell.  The removals may be made in any order: each one is certified on the filtration as
// it is when it is made, so every step preserves PH (the order of v38 and before, longest first over the whole graph,
// is one choice).  And the certificate of e = ab reads only edges with both ends in N[a] n N[b].  So: the vertices are
// cut into cells (cell[x], from the caller: compact pieces of space); an edge is owned by the earlier of its ends' cells
// (in the reference order below); a cell's subproblem is its vertices and their neighbours through present edges, with
// every present edge among them, the edges it does not own fixed (het_trim3), longest first as before.  That subproblem
// holds everything its certificates read, as it is at that moment, so the removals are certified on the whole
// filtration.  Two cells with no edge between them do not touch each other's subproblem: a cell changes only edges
// with an end in it, and the other's subproblem has no vertex of it.  The reference order: cells coloured greedily
// (no two adjacent cells share a colour), by colour, then by index; a cell starts once its adjacent cells earlier in
// that order are done.  So the result is that order's for any number of threads.  The subproblems are small (about
// the cell and its neighbours): their bitsets fit in cache and their rows are short, so the cost per edge stays that
// of a small input (v39 experiments: 0.35-0.4x the one-pass time at 10^5-3x10^5 points), and the large bitsets of the
// one pass are not made.  max_halo: the one pass instead when the cells' vertices with their neighbours (counted on the
// input graph) exceed max_halo times n (high dimension: every cell touches most others).
// merge_r: cells with fewer than merge_r x (mean degree) points are merged first (below).
// info_out (14): [0] 1 = cells used, 0 = one pass; [1] cells; [2] colours; [3] sum of subproblem vertices;
// [4] sum of subproblem edges; [5] largest subproblem (vertices); [6] largest subproblem (edges); [7] the estimate
// (vertices with neighbours / n, x1000; negative: minus the share of edges between cells x1000, when that share alone
// was too large); [8] longest chain of dependent cells; [9] subproblem time (us, all threads);
// [10] wall time of the cells (us); [11] threads used; [12] cells given; [13] cells run with all threads.
static int het_trim_cells_impl(int n, int M, const int* u, const int* v, const double* w, int qmask,
                              const int* limits, int threads, uint8_t* keep_out, long long* stats_out,
                              const int* cell_in, int ncells, double max_halo, double merge_r, long long* info_out,
                              const int* hint);
extern "C" int het_trim_cells(int n, int M, const int* u, const int* v, const double* w, int qmask,
                              const int* limits, int threads, uint8_t* keep_out, long long* stats_out,
                              const int* cell_in, int ncells, double max_halo, double merge_r, long long* info_out) {
  return het_trim_cells_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, cell_in, ncells, max_halo,
                             merge_r, info_out, nullptr);
}
// v42: het_trim_cells with per-edge apex hints (het_trim4), passed to the one pass and to every cell's subproblem
extern "C" int het_trim_cells2(int n, int M, const int* u, const int* v, const double* w, int qmask,
                               const int* limits, int threads, uint8_t* keep_out, long long* stats_out,
                               const int* cell_in, int ncells, double max_halo, double merge_r, long long* info_out,
                               const int* hint) {
  return het_trim_cells_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, cell_in, ncells, max_halo,
                             merge_r, info_out, hint);
}
static int het_trim_cells_impl(int n, int M, const int* u, const int* v, const double* w, int qmask,
                              const int* limits, int threads, uint8_t* keep_out, long long* stats_out,
                              const int* cell_in, int ncells, double max_halo, double merge_r, long long* info_out,
                              const int* hint) {
  const bool hprof = std::getenv("HET_PROF") != nullptr;
  long long info[14] = {0};
  auto out_info = [&]() { if (info_out) for (int k = 0; k < 14; ++k) info_out[k] = info[k]; };
  auto one_pass = [&]() {
    out_info();
    return het_trim_impl(n, M, u, v, w, qmask, limits, threads, keep_out, stats_out, nullptr, hint);
  };
  if (!cell_in || ncells < 2 || n < 2 || M < 1) return one_pass();
  for (int x = 0; x < n; ++x)
    if (cell_in[x] < 0 || cell_in[x] >= ncells) return one_pass();
  if (ncells > 4096) return one_pass();  // (the cell matrices below; callers use larger cells)
  const double t_all = het_now();
  info[12] = ncells;
  bool hint_geo = false;  // v48: a hint with the geometric bit (het_geo_hints): the subproblems check its apex below
  if (hint)
    for (int e = 0; e < M && !hint_geo; ++e) hint_geo = hint[e] >= 0 && (hint[e] & HET_GEO);
  vector<uint8_t> bnd(n, 0);  // v45: vertices with a neighbour in another (given) cell
  {  // a first look, before anything is built: the share of edges between two cells (the estimate below is about
     // 1 + 5.5 x that share on the v39 inputs); above 0.35 the cells cannot pay off
    long long cross = 0;
    for (int e = 0; e < M; ++e)
      if (cell_in[u[e]] != cell_in[v[e]]) { ++cross; bnd[u[e]] = bnd[v[e]] = 1; }
    if (cross > (max_halo - 1.0) / 4.6 * (double)M) {  // (0.35 at max_halo 2.6)
      info[7] = -(long long)std::llround(1000.0 * cross / M);
      if (hprof)
        fprintf(stderr, "het_trim: cells: %.0f%% of the edges between two cells: the one pass\n", 100.0 * cross / M);
      return one_pass();
    }
  }
  // v39: cells too small for their density are merged.  The certificates near a cell's border read the edges of the
  // cells not yet done, all still there (fixed); in a dense region (many neighbours per point) that floods every link
  // with late joiners (v39 experiments: one cell of a Gaussian mixture 18x slower than with nothing fixed).  A cell
  // with fewer than merge_r x (its mean degree) points (narrow against the threshold) joins the adjacent cell it shares
  // the most edges with, until none is left (the densest first).
  // (degrees and the edges between cells by one pass over the edges: nothing of size M is built before the decisions)
  vector<int> cell(cell_in, cell_in + n);
  vector<double> cdeg(ncells, 0.0), cpts(ncells, 0.0);
  for (int e = 0; e < M; ++e) { cdeg[cell[u[e]]] += 1; cdeg[cell[v[e]]] += 1; }
  for (int x = 0; x < n; ++x) cpts[cell[x]] += 1;
  vector<double> cn;  // v45: edges between two cells after merging (ncells x ncells; for the flood merging below)
  if (merge_r > 0) {
    vector<long long> cnt((size_t)ncells * ncells, 0);  // edges between two cells
    for (int e = 0; e < M; ++e) {
      const int a = cell[u[e]], b = cell[v[e]];
      if (a != b) { ++cnt[(size_t)a * ncells + b]; ++cnt[(size_t)b * ncells + a]; }
    }
    vector<int> to(ncells);
    for (int i = 0; i < ncells; ++i) to[i] = i;
    vector<char> live(ncells, 1);
    for (;;) {
      int i = -1;
      double worst = merge_r;
      // (v42 fix: a cell left without a neighbour (live 2) stays a cell but is not picked again; v39-v41 picked it
      // forever when its ratio stayed below merge_r: e.g. everything merged into one cell of fewer than merge_r x its
      // degree points, or an isolated small dense cluster)
      for (int k = 0; k < ncells; ++k)
        if (live[k] == 1 && cpts[k] > 0) {
          const double ratio = cpts[k] / std::max(cdeg[k] / cpts[k], 1e-9);
          if (ratio < worst) { worst = ratio; i = k; }
        }
      if (i < 0) break;
      int j = -1;
      long long best = 0;
      for (int k = 0; k < ncells; ++k)
        if (live[k] && k != i && cnt[(size_t)i * ncells + k] > best) { best = cnt[(size_t)i * ncells + k]; j = k; }
      if (j < 0) { live[i] = 2; continue; }  // (no neighbour: stays as it is)
      cpts[j] += cpts[i]; cdeg[j] += cdeg[i];
      cpts[i] = cdeg[i] = 0;
      live[i] = 0;
      to[i] = j;
      for (int k = 0; k < ncells; ++k) {
        const long long c2 = cnt[(size_t)i * ncells + k];
        if (!c2 || k == j) continue;
        cnt[(size_t)j * ncells + k] += c2; cnt[(size_t)k * ncells + j] += c2;
        cnt[(size_t)i * ncells + k] = cnt[(size_t)k * ncells + i] = 0;
      }
      cnt[(size_t)i * ncells + j] = cnt[(size_t)j * ncells + i] = 0;
    }
    // relabel: the surviving cells in their order
    vector<int> nid(ncells, -1);
    int nn = 0;
    for (int k = 0; k < ncells; ++k) if (live[k]) nid[k] = nn++;
    auto root = [&](int k) { while (to[k] != k) k = to[k]; return k; };
    vector<double> p2(nn), d2(nn);
    for (int k = 0; k < ncells; ++k) if (live[k]) { p2[nid[k]] = cpts[k]; d2[nid[k]] = cdeg[k]; }
    for (int x = 0; x < n; ++x) cell[x] = nid[root(cell[x])];
    cn.assign((size_t)nn * nn, 0.0);
    for (int k = 0; k < ncells; ++k)
      if (live[k])
        for (int l = 0; l < ncells; ++l)
          if (live[l] && cnt[(size_t)k * ncells + l]) cn[(size_t)nid[k] * nn + nid[l]] = (double)cnt[(size_t)k * ncells + l];
    ncells = nn;
    cpts.swap(p2);
    cdeg.swap(d2);
  }
  if (ncells < 2) {
    info[1] = ncells;
    if (hprof) fprintf(stderr, "het_trim: cells: merged into one cell: the one pass\n");
    return one_pass();
  }
  // one cell with more than half of the work (a dense cluster merged whole): the cells cannot localise or share that
  // work (v39: Gaussian mixture 3x10^5 points, 59% of the edges in one cell: 1.22x the one pass; v41, with the dense
  // cell's rows fixed: 0.98-1.0x at 10^5-3x10^5 points and 1.11x at 10^6, 2 threads).  v45, with the flood merging, 2
  // threads: 10^5 points 1.12x, 3x10^5 1.04x, 10^6 (44.7 M edges) 0.90x the one pass (0.99x without the flood
  // merging), but at 3560 MB peak against the one pass's 3085 MB (the edges by vertex, the subproblem arrays of the
  // dense cell and its own trimming): the one pass still.  HET_CELLS_BIG: the share (0.5; 1: never).  Checked before
  // anything of size M is built (the flood merging only joins cells), and again after the flood merging.
  // v46: from 2^19 points on, the cells all the same (HET_CELLS_BIG_N): the large cell reads the edges into arrays of
  // the exact size, freed early, the CSR is made only for the other cells (10^6 mixture: 2875 MB peak against the one
  // pass's 3085), and the gated flood merging still makes a cluster's core whole.  2 threads, hints as hetph makes
  // them: Gaussian mixture 10^6 0.87x the one pass, 6x10^5 0.99x (0.90 / 0.95 with both on v46's hint rule), but 3x10^5
  // 0.98-0.99x and 10^5 1.02-1.06x: the one pass below.
  // v47: from 2^18 points.  The measured cause: the one pass's time per edge grows with n (one thread, the mixture:
  // 0.52, 0.86 and 1.31 us at 10^5, 3x10^5 and 6x10^5 points), while the large cell's subproblem stays near its own
  // points (59-65% of the work in every size).  With v47's code the cells against the one pass (2 threads, an A/A line
  // beside): 10^5 1.05 (A/A 0.97), 2x10^5 1.00 (1.00), 3x10^5 0.94 (0.99); 6x10^5 0.86 (one round).
  double big_max = 0.5;
  if (const char* s = std::getenv("HET_CELLS_BIG")) big_max = std::atof(s);
  long long big_n = 1LL << 18;
  if (const char* s = std::getenv("HET_CELLS_BIG_N")) big_n = std::atoll(s);
  auto one_big = [&]() {
    if ((long long)n >= big_n) return false;
    double tot = 0, big = 0;
    for (int i = 0; i < ncells; ++i) { tot += cdeg[i]; big = std::max(big, cdeg[i]); }
    if (!(big_max < 1.0 && big > big_max * tot)) return false;
    info[0] = 0;
    info[1] = ncells;
    if (hprof)
      fprintf(stderr, "het_trim: cells: one cell holds %.0f%% of the edges after merging: the one pass\n", 100.0 * big / tot);
    return true;
  };
  if (one_big()) return one_pass();
  // incident edges of every vertex (CSR, both ends).  v46: made when a cell first reads it (a large cell reads the
  // edges themselves; the dense cell of the 10^6 mixture runs first, before 2M ints of these exist)
  uvector<int> off, inc;
  std::mutex csr_mu;
  bool csr_made = false;
  auto make_csr = [&]() {
    std::lock_guard<std::mutex> lk(csr_mu);
    if (csr_made) return;
    off.assign(n + 1, 0);
    {
      vector<int> dg(n, 0);
      for (int e = 0; e < M; ++e) { ++dg[u[e]]; ++dg[v[e]]; }
      off[0] = 0;
      for (int x = 0; x < n; ++x) off[x + 1] = off[x] + dg[x];
    }
    inc.assign(2 * (size_t)M, 0);
    {
      vector<int> pos(off.begin(), off.end() - 1);
      for (int e = 0; e < M; ++e) { inc[pos[u[e]]++] = e; inc[pos[v[e]]++] = e; }
    }
    csr_made = true;
  };
  // v45: the other cells each vertex has a neighbour in (aoff / acl), from the edges between two cells: only the edges
  // between two boundary vertices are read (bnd: a neighbour in another given cell; merging only joins cells).  For the
  // flood merging and the cells' adjacency and halo estimate below (v39-v44: a pass over every vertex's edges).
  vector<int> aoff(n + 1, 0), acl;
  auto adjacent_cells = [&]() {
    std::fill(aoff.begin(), aoff.end(), 0);
    for (int e = 0; e < M; ++e) {
      const int x = u[e], y = v[e];
      if (!(bnd[x] & bnd[y])) continue;
      if (cell[x] != cell[y]) { ++aoff[x + 1]; ++aoff[y + 1]; }
    }
    for (int x = 0; x < n; ++x) aoff[x + 1] += aoff[x];
    acl.assign(aoff[n], 0);
    vector<int> pos(aoff.begin(), aoff.end() - 1);
    for (int e = 0; e < M; ++e) {
      const int x = u[e], y = v[e];
      if (!(bnd[x] & bnd[y])) continue;
      const int cx = cell[x], cy = cell[y];
      if (cx != cy) { acl[pos[x]++] = cy; acl[pos[y]++] = cx; }
    }
    int w = 0;  // (each cell once per vertex, in order of first appearance)
    vector<int> stamp(ncells, -1);
    for (int x = 0; x < n; ++x) {
      const int a = aoff[x], b = aoff[x + 1];
      aoff[x] = w;
      for (int t = a; t < b; ++t)
        if (stamp[acl[t]] != x) { stamp[acl[t]] = x; acl[w++] = acl[t]; }
      bnd[x] = w > aoff[x];
    }
    aoff[n] = w;
    acl.resize(w);
  };
  adjacent_cells();
  // v45: cells merged by the flood from their neighbours.  When a cell goes before an adjacent cell, its subproblem
  // holds the edges among its halo vertices on that side all present and fixed (none trimmed yet); they make late
  // joiners for the certificates of the cell's own edges near the border, and the denser the cell, the more own edges
  // each of them reaches (v45, Gaussian mixture 10^6 points, merge_r 32: about 1.5 us more per fixed edge at mean
  // degree 55, 3 us at 100-160, 7 us at 311, 23 us at 595; a dense cluster cut into a core and outer cells by the
  // ratio above (the outer cells just over it) spent 3.0 us per own edge in the core against 2.0 us when whole).
  // H[i][j]: the edges with both ends outside cell i and adjacent to it, with an end in j (those fixed in i's
  // subproblem when i goes before j).  The denser cell of two goes first (the order below), so a cell is flooded by
  // its sparser neighbours: j is merged into its denser neighbour i while H[i][j] x (i's mean degree) / (the edges of
  // i and j) > flood (HET_CELL_FLOOD; the largest first): the flood removed against the merged cell's work.  Merging
  // moves the border outwards, where the density and the flood are lower.  (Against i's edges alone the ratio ran away
  // on a uniform cube 3x10^5: a large cell next to a slightly denser small one always looked flooded, and 64 cells
  // became one of 89 k points and 30 small ones, 2.1x the time.)  Only with merging on (merge_r > 0).
  // Off by default (flood 0): with 6 it made the mixture 10^6 run as cells 0.90x the one pass (0.99x without it) and a
  // dense cube 10^5 (degree 280) one cell (the one pass, 0.93x the cells); but uniform clouds flood their cells as
  // much (ratios 6-17 at degree 85-190), and merging them cost: cube 10^5 at degree 87 1.08x (two pairs), at degree
  // 140 1.36x (with 8: 1.16x; one cell, the one pass, is 1.32x there).  The ratio does not tell a cluster's core
  // from a uniform cloud.
  {
    double flood = 6.0;
    if (const char* s = std::getenv("HET_CELL_FLOOD")) flood = std::atof(s);
    if (merge_r > 0 && flood > 0 && ncells >= 2) {
      const double tf = het_now();
      const int nc = ncells;
      vector<double> H((size_t)nc * nc, 0.0), inner(nc, 0.0);
      for (int i = 0; i < nc; ++i) {
        double cr = 0;
        for (int k = 0; k < nc; ++k) cr += cn[(size_t)i * nc + k];
        inner[i] = (cdeg[i] - cr) / 2;
      }
      {
        // a boundary vertex in one word: its cell (12 bits; ncells <= 4096), the number of its other cells (3 bits; 7:
        // more than 4, then the list) and up to 4 of them (12 bits each)
        vector<uint64_t> sg(n, 0);
        for (int x = 0; x < n; ++x) {
          const int a = aoff[x], k = aoff[x + 1] - a;
          if (!k) continue;
          uint64_t w = (uint64_t)cell[x] | ((uint64_t)(k > 4 ? 7 : k) << 12);
          if (k <= 4)
            for (int t = 0; t < k; ++t) w |= (uint64_t)acl[a + t] << (15 + 12 * t);
          sg[x] = w;
        }
        // the edges in ranges over the threads, a matrix each (summed: counts, so the same for any split)
        int TH = threads < 0 ? -threads : threads;
        if (TH == 0) TH = (int)std::thread::hardware_concurrency();
        TH = (int)std::max<long long>(1, std::min<long long>(std::min(TH, 8), (long long)M >> 20));
        const int TF = (nc <= 1024) ? std::max(1, TH) : 1;
        vector<vector<double>> Hs(TF - 1, vector<double>((size_t)nc * nc, 0.0));
        auto job = [&](int t) {
          double* Ht = t == 0 ? H.data() : Hs[t - 1].data();
          const long long e0 = (long long)M * t / TF, e1 = (long long)M * (t + 1) / TF;
          for (long long e = e0; e < e1; ++e) {
            const int x = u[e], y = v[e];
            if (!(bnd[x] & bnd[y])) continue;
            const uint64_t sx = sg[x], sy = sg[y];
            const int cx = (int)(sx & 4095), cy = (int)(sy & 4095);
            const int nx = (int)((sx >> 12) & 7), ny = (int)((sy >> 12) & 7);
            auto hit = [&](int p) {
              if (p == cy) return;  // (p is never cx)
              bool in = false;
              if (ny <= 4) {
                for (int b = 0; b < ny && !in; ++b) in = (int)((sy >> (15 + 12 * b)) & 4095) == p;
              } else {
                for (int t2 = aoff[y]; t2 < aoff[y + 1] && !in; ++t2) in = acl[t2] == p;
              }
              if (!in) return;
              Ht[(size_t)p * nc + cx] += 1;
              if (cy != cx) Ht[(size_t)p * nc + cy] += 1;
            };
            if (nx <= 4) {
              for (int a = 0; a < nx; ++a) hit((int)((sx >> (15 + 12 * a)) & 4095));
            } else {
              for (int t2 = aoff[x]; t2 < aoff[x + 1]; ++t2) hit(acl[t2]);
            }
          }
        };
        if (TF == 1) job(0);
        else {
          vector<std::thread> th;
          for (int t = 1; t < TF; ++t) th.emplace_back(job, t);
          job(0);
          for (auto& h : th) h.join();
          for (auto& Ht : Hs)
            for (size_t k = 0; k < Ht.size(); ++k) H[k] += Ht[k];
        }
      }
      vector<double> pts(cpts), ends(cdeg);
      vector<char> on(nc, 1);
      vector<int> to(nc);
      for (int i = 0; i < nc; ++i) to[i] = i;
      // i before j: the larger mean degree, then the smaller index (the visiting order below)
      auto before = [&](int i, int j) {
        const double a = ends[i] * pts[j], b = ends[j] * pts[i];
        return a > b || (a == b && i < j);
      };
      vector<double> E(nc);  // a cell's edges (with an end in it)
      for (int i = 0; i < nc; ++i) {
        E[i] = inner[i];
        for (int k = 0; k < nc; ++k) E[i] += cn[(size_t)i * nc + k];
      }
      // v46: the merge must leave a cell denser than its surroundings: the merged cell's mean degree at least kappa
      // times its neighbours' (weighted by the edges to them; HET_CELL_CONTRAST, default 1.25).  A cluster's core and
      // its shell pass it (1.26-2.41 on the Gaussian mixtures), the cells of a uniform cloud do not (0.95-1.02).
      double kappa = 1.25;
      if (const char* s = std::getenv("HET_CELL_CONTRAST")) kappa = std::atof(s);
      vector<double> S(nc, 0.0), W(nc, 0.0);  // sum over the neighbours of the edges to them x their degree, and of the edges
      auto sw = [&](int i) {
        double sa = 0, wa = 0;
        const double* ci = &cn[(size_t)i * nc];
        for (int k = 0; k < nc; ++k)
          if (ci[k] > 0 && on[k] && k != i) { sa += ci[k] * ends[k] / std::max(1.0, pts[k]); wa += ci[k]; }
        S[i] = sa;
        W[i] = wa;
      };
      auto dense_inside = [&](int i, int j) {
        if (!(kappa > 0)) return true;
        const double cij = cn[(size_t)i * nc + j];
        const double di = ends[i] / std::max(1.0, pts[i]), dj = ends[j] / std::max(1.0, pts[j]);
        const double Sm = S[i] + S[j] - cij * (di + dj), Wm = W[i] + W[j] - 2 * cij;
        if (!(Wm > 0.5) || !(Sm > 0)) return true;  // (no other neighbours)
        const double dm = (ends[i] + ends[j]) / std::max(1.0, pts[i] + pts[j]);
        return dm * Wm >= kappa * Sm;
      };
      auto row = [&](int i, int& bj) {  // i's largest flood ratio and the neighbour giving it
        bj = -1;
        if (!on[i] || pts[i] <= 0) return 0.0;
        const double* ci = &cn[(size_t)i * nc];
        const double d = ends[i] / pts[i];
        double best = 0;
        for (int j = 0; j < nc; ++j)
          if (ci[j] > 0 && on[j] && j != i && before(i, j)) {
            const double q = H[(size_t)i * nc + j] * d / std::max(1.0, E[i] + E[j] - ci[j]);
            if (q > best && dense_inside(i, j)) { best = q; bj = j; }
          }
        return best;
      };
      for (int i = 0; i < nc; ++i) sw(i);
      vector<double> bq(nc);
      vector<int> bj(nc);
      for (int i = 0; i < nc; ++i) bq[i] = row(i, bj[i]);
      vector<int> mark(nc, -1);
      int merges = 0;
      // v47: the cells' adjacency before the merges (for the schedule check below, simulated for 2 threads whatever the
      // threads asked: the cells, and so the decisions, stay the same for every thread count)
      const int TS = 2;
      vector<double> cn0, inner0, H0, E0;  // (the edges between cells and inside them, the floods, before the merges)
      if (TS > 1 && nc <= 2048) {
        cn0 = cn;
        inner0 = inner;
        H0 = H;
        E0 = E;
      }
      for (;;) {
        int i = -1;
        double best = flood;
        for (int k = 0; k < nc; ++k) if (on[k] && bq[k] > best) { best = bq[k]; i = k; }
        if (i < 0) break;
        const int j = bj[i];
        if (hprof)
          fprintf(stderr, "het_trim: cells: flood %.1f: cell %d (%.0f points, mean degree %.0f) joins cell %d (%.0f points, "
                  "mean degree %.0f)\n", best, j, pts[j], ends[j] / std::max(1.0, pts[j]), i, pts[i],
                  ends[i] / std::max(1.0, pts[i]));
        inner[i] += inner[j] + cn[(size_t)i * nc + j];
        E[i] += E[j] - cn[(size_t)i * nc + j];
        pts[i] += pts[j]; ends[i] += ends[j];
        pts[j] = ends[j] = inner[j] = E[j] = 0;
        on[j] = 0;
        to[j] = i;
        ++merges;
        for (int k = 0; k < nc; ++k) {
          if (k == i || k == j) continue;
          const size_t ik = (size_t)i * nc + k, jk = (size_t)j * nc + k, ki = (size_t)k * nc + i, kj = (size_t)k * nc + j;
          cn[ik] += cn[jk]; cn[ki] = cn[ik];
          H[ki] += H[kj];  // (j's edges near k: now the merged cell's)
          H[ik] += H[jk];  // (the edges near j: now near the merged cell; those near both count twice)
          cn[jk] = cn[kj] = H[jk] = H[kj] = 0;
        }
        cn[(size_t)i * nc + j] = cn[(size_t)j * nc + i] = H[(size_t)i * nc + j] = H[(size_t)j * nc + i] = 0;
        bq[j] = 0;
        bj[j] = -1;
        // the merged cell's degree and edges changed: the sums of it and its neighbours, then the rows of those and of
        // their neighbours (whose gates read those sums), and of the cells that pointed at i or j
        vector<int> A(1, i);
        for (int k = 0; k < nc; ++k) if (on[k] && k != i && cn[(size_t)i * nc + k] > 0) A.push_back(k);
        for (int k : A) sw(k);
        for (int k : A) {
          mark[k] = merges;
          for (int l = 0; l < nc; ++l) if (on[l] && cn[(size_t)k * nc + l] > 0) mark[l] = merges;
        }
        for (int k = 0; k < nc; ++k)
          if (on[k] && (mark[k] == merges || bj[k] == j || bj[k] == i)) bq[k] = row(k, bj[k]);
      }
      // v47: the merges must not lengthen the cells' schedule much.  A merged cell runs on one thread unless it holds 1/T
      // of the work left (as the cells' scheduler below decides), so merged cores next to each other run one after the
      // other: 2 Gaussian blobs of sigma 0.1 in 3x10^5 points, 4 merges made two cores of 37500 points that ran 7.0 s
      // and 5.0 s on one thread each, one after the other (1.36x the cells without the merges), while the 10^6 mixture's
      // merges made its second cluster one cell that runs on all threads after the core (0.93x).  So the schedule is
      // simulated as the scheduler runs it (colours by density, the reference order, a cell's time its own edges --
      // those inside it and those to later neighbours --, its threads by edge ends: all when nothing else can run or it
      // holds 1/T of the work left, k threads 1 + (k - 1) / 2 times as fast), with the merges and without.  The merges
      // stay if the time is at most 1.10 times that without: the simulation leaves out what the merges save (the
      // neighbours' flood) and finds the 10^6 mixture's merges 7.6% longer (they save 7.6%), the sigma 0.1 blobs' 21%
      // longer (HET_CELL_SCHED: the factor; 0: no check).  Not caught: wider blobs where the merged cores cost more per
      // edge than the simulation says (sigma 0.06-0.08: 5-12% slower than without the merges, simulated 1.00-1.06).
      double ms_with = -1, ms_without = -1, sched_max = 1.10;
      if (const char* sc = std::getenv("HET_CELL_SCHED")) sched_max = std::atof(sc);
      if (merges && TS > 1 && sched_max > 0 && !cn0.empty()) {
        // (a cell's time: its own edges, those inside it and those to later neighbours (the earlier cell of two owns
        // the edges between them); the threads as the scheduler gives them, by edge ends)
        auto makespan = [&](const vector<int>& ids, const vector<double>& cnv, const vector<double>& inn,
                            const vector<double>& wv, const vector<double>& pv, const vector<double>& Hv,
                            const vector<double>& Ev, double phi) -> double {
          auto adjf = [&](int a, int b) { return cnv[(size_t)a * nc + b] > 0; };
          const int m = (int)ids.size();
          if (m == 0) return 0.0;
          vector<int> vis(m);
          for (int a = 0; a < m; ++a) vis[a] = a;
          std::stable_sort(vis.begin(), vis.end(), [&](int a, int b) {
            return wv[ids[a]] * pv[ids[b]] > wv[ids[b]] * pv[ids[a]];
          });
          vector<int> col(m, -1), vpos(m), used(m + 1, -1);
          for (int k = 0; k < m; ++k) vpos[vis[k]] = k;
          for (int a : vis) {
            for (int b = 0; b < m; ++b)
              if (b != a && col[b] >= 0 && adjf(ids[a], ids[b])) used[col[b]] = a;
            int q = 0;
            while (used[q] == a) ++q;
            col[a] = q;
          }
          vector<int> by(m), rk(m);
          for (int a = 0; a < m; ++a) by[a] = a;
          std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
            return col[a] < col[b] || (col[a] == col[b] && vpos[a] < vpos[b]);
          });
          for (int k = 0; k < m; ++k) rk[by[k]] = k;
          vector<int> np(m, 0);
          vector<vector<int>> sc(m);
          vector<double> own(m, 0.0);
          for (int a = 0; a < m; ++a) {
            own[a] = inn[ids[a]];
            double fl = 0;
            for (int b = 0; b < m; ++b)
              if (b != a && adjf(ids[a], ids[b])) {
                if (rk[b] < rk[a]) { ++np[a]; sc[b].push_back(a); }
                else { own[a] += cnv[(size_t)ids[a] * nc + ids[b]]; fl += Hv[(size_t)ids[a] * nc + ids[b]]; }
              }
            // the flood of the later neighbours' edges (still there when this cell runs) in its links
            const double da = wv[ids[a]] / std::max(1.0, pv[ids[a]]);
            own[a] *= 1.0 + phi * da * fl / std::max(1.0, Ev[ids[a]]);
          }
          double rest = 0;
          for (int a = 0; a < m; ++a) rest += wv[ids[a]];
          vector<int> ready;
          for (int a = 0; a < m; ++a) if (np[a] == 0) ready.push_back(a);
          // running cells: (finish time, cell, threads)
          std::priority_queue<std::tuple<double, int, int>, vector<std::tuple<double, int, int>>,
                              std::greater<std::tuple<double, int, int>>> run;
          double now = 0;
          int busy = 0, left = m;
          while (left > 0) {
            while (!ready.empty() && busy < TS) {
              auto it = std::min_element(ready.begin(), ready.end(), [&](int a, int b) { return rk[a] < rk[b]; });
              const int a = *it;
              *it = ready.back();
              ready.pop_back();
              int k = 1;
              if (TS - busy > 1 && ((ready.empty() && run.empty()) || wv[ids[a]] * TS >= rest)) k = TS - busy;
              rest -= wv[ids[a]];
              busy += k;
              run.push({now + own[a] / (1.0 + 0.5 * (k - 1)), a, k});
            }
            if (run.empty()) break;  // (cannot happen: a cell is always ready or running)
            const auto [t, a, k] = run.top();
            run.pop();
            now = t;
            busy -= k;
            --left;
            for (int b : sc[a]) if (--np[b] == 0) ready.push_back(b);
          }
          return now;
        };
        vector<int> ids0(nc), ids1;
        for (int k = 0; k < nc; ++k) ids0[k] = k;
        for (int k = 0; k < nc; ++k) if (on[k]) ids1.push_back(k);
        // (HET_CELL_PHI: a weight for the flood of the later neighbours' edges in a cell's time, 0 by default: with it the
        // simulation found the merges of every blob cloud shorter, the wide blobs' too, where they cost 5-12%)
        double phi = 0.0;
        if (const char* sp = std::getenv("HET_CELL_PHI")) phi = std::atof(sp);
        ms_without = makespan(ids0, cn0, inner0, cdeg, cpts, H0, E0, phi);
        ms_with = makespan(ids1, cn, inner, ends, pts, H, E, phi);
        if (hprof)
          fprintf(stderr, "het_trim: cells: the schedule with the %d merges %.3g, without %.3g (own edges, x %.3f): %s\n",
                  merges, ms_with, ms_without, ms_with / std::max(1e-300, ms_without),
                  ms_with <= sched_max * ms_without ? "kept" : "undone");
        if (ms_with > sched_max * ms_without) merges = 0;
      }
      if (merges) {
        vector<int> nid(nc, -1);
        int nn = 0;
        for (int k = 0; k < nc; ++k) if (on[k]) nid[k] = nn++;
        auto root = [&](int k) { while (to[k] != k) k = to[k]; return k; };
        vector<double> p2(nn), d2(nn);
        for (int k = 0; k < nc; ++k) if (on[k]) { p2[nid[k]] = pts[k]; d2[nid[k]] = ends[k]; }
        vector<int> cm(nc);
        for (int k = 0; k < nc; ++k) cm[k] = nid[root(k)];
        for (int x = 0; x < n; ++x) cell[x] = cm[cell[x]];
        ncells = nn;
        cpts.swap(p2);
        cdeg.swap(d2);
        // the lists on the merged cells: mapped, without the vertex's own cell, each cell once
        int w = 0;
        vector<int> stamp(nn, -1);
        for (int x = 0; x < n; ++x) {
          const int a = aoff[x], b = aoff[x + 1], cx = cell[x];
          aoff[x] = w;
          stamp[cx] = x;
          for (int t = a; t < b; ++t) {
            const int q = cm[acl[t]];
            if (stamp[q] != x) { stamp[q] = x; acl[w++] = q; }
          }
          bnd[x] = w > aoff[x];
        }
        aoff[n] = w;
        acl.resize(w);
      }
      if (hprof)
        fprintf(stderr, "het_trim: cells: %d merged by their flood: %d cells (%.3f s)\n", merges, ncells, het_now() - tf);
    }
  }
  info[1] = ncells;
  // (a late one pass: the arrays above released first)
  auto release = [&]() {
    uvector<int>().swap(inc);  // (v46: none made yet here)
    uvector<int>().swap(off);
    vector<int>().swap(acl);
    vector<int>().swap(aoff);
    vector<double>().swap(cn);
  };
  if (ncells < 2) {
    if (hprof) fprintf(stderr, "het_trim: cells: merged into one cell: the one pass\n");
    release();
    return one_pass();
  }
  if (one_big()) {
    release();
    return one_pass();
  }
  // cell adjacency, and the estimate: every vertex counted once more for each other cell it has a neighbour in
  vector<uint8_t> adj((size_t)ncells * ncells, 0);
  const long long halo_pairs = (long long)acl.size();
  for (int x = 0; x < n; ++x) {
    const int cx = cell[x];
    for (int t = aoff[x]; t < aoff[x + 1]; ++t) adj[(size_t)cx * ncells + acl[t]] = adj[(size_t)acl[t] * ncells + cx] = 1;
  }
  vector<int>().swap(acl);
  vector<int>().swap(aoff);
  const double halo_est = (double)(n + halo_pairs) / n;
  info[7] = (long long)std::llround(1000.0 * halo_est);
  if (halo_est > max_halo) {
    if (hprof)
      fprintf(stderr, "het_trim: cells: %d cells, vertices with neighbours %.2f x n > %.2f: the one pass\n", ncells,
              halo_est, max_halo);
    release();
    return one_pass();
  }
  info[0] = 1;
  // greedy colouring, the densest cells first (they then come first in the reference order, and a sparser neighbour
  // finds their edges already trimmed); reference order = (colour, that visiting order)
  vector<int> visit(ncells);
  for (int i = 0; i < ncells; ++i) visit[i] = i;
  std::stable_sort(visit.begin(), visit.end(), [&](int a, int b) { return cdeg[a] * cpts[b] > cdeg[b] * cpts[a]; });
  vector<int> col(ncells, -1), vpos(ncells);
  for (int k = 0; k < ncells; ++k) vpos[visit[k]] = k;
  int ncol = 0;
  {
    vector<int> used(ncells + 1, -1);
    for (int i : visit) {
      for (int j = 0; j < ncells; ++j)
        if (adj[(size_t)i * ncells + j] && col[j] >= 0) used[col[j]] = i;
      int q = 0;
      while (used[q] == i) ++q;
      col[i] = q;
      ncol = std::max(ncol, q + 1);
    }
  }
  info[2] = ncol;
  vector<int> byrank(ncells), rank(ncells);
  for (int i = 0; i < ncells; ++i) byrank[i] = i;
  std::stable_sort(byrank.begin(), byrank.end(), [&](int a, int b) {
    return col[a] < col[b] || (col[a] == col[b] && vpos[a] < vpos[b]);
  });
  for (int k = 0; k < ncells; ++k) rank[byrank[k]] = k;
  // dependencies: adjacent cells earlier in the reference order
  vector<int> npred(ncells, 0), depth(ncells, 1);
  vector<vector<int>> succ(ncells);
  for (int k = 0; k < ncells; ++k) {
    const int i = byrank[k];
    for (int j = 0; j < ncells; ++j)
      if (adj[(size_t)i * ncells + j] && rank[j] < k) {
        ++npred[i];
        succ[j].push_back(i);
        depth[i] = std::max(depth[i], depth[j] + 1);
      }
  }
  for (int i = 0; i < ncells; ++i) info[8] = std::max<long long>(info[8], depth[i]);
  // vertices of every cell
  uvector<int> coff(ncells + 1), cver(n);
  {
    vector<int> cnt(ncells, 0);
    for (int x = 0; x < n; ++x) ++cnt[cell[x]];
    coff[0] = 0;
    for (int i = 0; i < ncells; ++i) coff[i + 1] = coff[i] + cnt[i];
    vector<int> pos(coff.begin(), coff.end() - 1);
    for (int x = 0; x < n; ++x) cver[pos[cell[x]]++] = x;  // (increasing labels within a cell)
  }
  uint8_t* alive = keep_out;
  std::memset(alive, 1, (size_t)M);
  int T = threads;
  if (T < 0) T = -T;
  if (T == 0) T = (int)std::thread::hardware_concurrency();
  T = std::max(1, std::min(T, ncells));
  info[11] = T;
  std::mutex mu;
  std::condition_variable cv;
  vector<int> ready;  // cells whose earlier neighbours are done (taken by rank)
  for (int i = 0; i < ncells; ++i) if (npred[i] == 0) ready.push_back(i);
  int left = ncells, running = 0, busy = 0;  // (busy: threads in use: never more than T)
  double rest = 0;  // work not started (sum of degrees of the cells' vertices)
  for (int i = 0; i < ncells; ++i) rest += cdeg[i];
  long long st_sum[9] = {0};
  long long wide = 0;  // cells run with all threads
  long long sub_v = 0, sub_e = 0, max_v = 0, max_e = 0;
  double sub_t = 0;
  const bool clog = std::getenv("HET_CELLS_LOG") != nullptr;  // (v39: one line per cell)
  // v46: a cell with this share of the edge ends or more reads the edges themselves (HET_CELL_SCAN; 0: every cell)
  double scan_share = 0.25;
  if (const char* sc = std::getenv("HET_CELL_SCAN")) scan_share = std::atof(sc);
  auto worker = [&]() {
    t_quiet = true;
    vector<int> loc(n, -1), S, lu, lv, gid, lh;
    vector<double> lw;
    vector<double> rmin;  // v48: per subproblem vertex, the shortest removed edge to another one (geometric apexes)
    vector<uint8_t> fx, kp;
    long long st[9];
    long long my_v = 0, my_e = 0, my_mv = 0, my_me = 0, my_st[9] = {0};
    double my_t = 0;
    for (;;) {
      int i = -1, nthr = 1;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return (!ready.empty() && busy < T) || left == 0; });
        if (left == 0) break;
        auto it = std::min_element(ready.begin(), ready.end(), [&](int a, int b) { return rank[a] < rank[b]; });
        i = *it;
        *it = ready.back();
        ready.pop_back();
        // all threads for this cell when nothing else can run now, or when it is at least 1/T of the work left (its
        // decisions do not depend on the threads); else one
        if (T - busy > 1 && ((ready.empty() && running == 0) || cdeg[i] * T >= rest)) { nthr = -(T - busy); ++wide; }
        rest -= cdeg[i];
        ++running;
        busy += nthr < 0 ? -nthr : 1;
      }
      const double t0 = het_now();
      // v46: a large cell (a quarter of the edge ends or more) reads the edges themselves, in three passes (its
      // vertices' neighbours, its edges counted, then filled) into arrays of the exact size, freed after it, the
      // endpoints and hints as soon as its trimming has read them; the others read the CSR, made on first need.  (The
      // 10^6 mixture as cells peaked at 3560 MB with v45's way: the CSR, the doubling vectors, all of the arrays
      // through the dense cell's trimming.)  The edges come in the input's order either way for inputs listed by
      // their lower end (hetpy's): the same subproblems.
      const bool big = cdeg[i] >= scan_share * 2.0 * (double)M;
      if (!big) make_csr();
      // the subproblem: the cell's vertices and their neighbours through present edges (the edges at a vertex of the
      // cell are not owned by a cell running now: such a cell would be adjacent)
      S.clear();
      for (int k = coff[i]; k < coff[i + 1]; ++k) { const int x = cver[k]; loc[x] = 0; S.push_back(x); }
      if (big) {
        for (int e = 0; e < M; ++e) {
          if (!alive[e]) continue;
          const int a = u[e], b = v[e];
          if (cell[a] == i && loc[b] < 0) { loc[b] = 0; S.push_back(b); }
          if (cell[b] == i && loc[a] < 0) { loc[a] = 0; S.push_back(a); }
        }
      } else {
        for (int k = coff[i]; k < coff[i + 1]; ++k) {
          const int x = cver[k];
          for (int t = off[x]; t < off[x + 1]; ++t) {
            const int e = inc[t];
            if (!alive[e]) continue;
            const int y = u[e] == x ? v[e] : u[e];
            if (loc[y] < 0) { loc[y] = 0; S.push_back(y); }
          }
        }
      }
      std::sort(S.begin(), S.end());  // (labels in the input's order: ties of equal values as in the one pass)
      for (int k = 0; k < (int)S.size(); ++k) loc[S[k]] = k;
      // v48: a geometric apex z of an own edge of value s stands only if no edge of z to another vertex here shorter than
      // s was removed by an earlier cell (the lens's points are all here: they are neighbours of the edge's end in this
      // cell; and this cell removes its own edges longest first)
      const bool geo_any = hint_geo;
      if (geo_any) {
        rmin.assign(S.size(), INF);
        if (big) {
          for (int e = 0; e < M; ++e) {
            const int la = loc[u[e]], lb = loc[v[e]];
            if (la < 0 || lb < 0 || alive[e]) continue;  // (both ends here first: no cell running now owns such an edge)
            rmin[la] = std::min(rmin[la], w[e]);
            rmin[lb] = std::min(rmin[lb], w[e]);
          }
        } else {
          for (int k = 0; k < (int)S.size(); ++k) {
            const int x = S[k];
            for (int t = off[x]; t < off[x + 1]; ++t) {
              const int e = inc[t];
              const int y = u[e] == x ? v[e] : u[e];
              if (loc[y] >= 0 && !alive[e]) rmin[k] = std::min(rmin[k], w[e]);
            }
          }
        }
      }
      // the hint of an edge here: its apex's label here (-1 outside); the geometric bit only for an own edge whose apex
      // stands (above)
      auto lhint = [&](int e, bool own) -> int {
        const int h = hint[e];
        if (h < 0) return -1;
        const int z = h & ~HET_GEO;
        if (z >= n || loc[z] < 0) return -1;
        const int lz = loc[z];
        return (own && geo_any && (h & HET_GEO) && rmin[lz] >= w[e]) ? (lz | HET_GEO) : lz;
      };
      // its edges: present, both ends in S (read only when both ends are in S: no cell running now owns such an
      // edge), each once from its lower end; fixed unless this cell owns it
      lu.clear(); lv.clear(); lw.clear(); fx.clear(); gid.clear(); lh.clear();
      if (big) {
        long long m0 = 0;
        for (int e = 0; e < M; ++e) m0 += alive[e] && u[e] != v[e] && loc[u[e]] >= 0 && loc[v[e]] >= 0;
        lu.resize(m0); lv.resize(m0); lw.resize(m0); fx.resize(m0); gid.resize(m0);
        if (hint) lh.resize(m0);
        long long q = 0;
        for (int e = 0; e < M; ++e) {
          if (!alive[e]) continue;
          const int a = u[e], b = v[e];
          const int la = loc[a], lb = loc[b];
          if (a == b || la < 0 || lb < 0) continue;
          const int cu = cell[a], cvv = cell[b];
          const int ow = rank[cu] <= rank[cvv] ? cu : cvv;
          lu[q] = std::min(la, lb);
          lv[q] = std::max(la, lb);
          lw[q] = w[e];
          fx[q] = ow != i;
          gid[q] = e;
          if (hint) lh[q] = lhint(e, ow == i);
          ++q;
        }
      } else {
        for (int k = 0; k < (int)S.size(); ++k) {
          const int x = S[k];
          for (int t = off[x]; t < off[x + 1]; ++t) {
            const int e = inc[t];
            const int y = u[e] == x ? v[e] : u[e];
            if (y <= x || loc[y] < 0 || !alive[e]) continue;
            const int cu = cell[x], cvv = cell[y];
            const int ow = rank[cu] <= rank[cvv] ? cu : cvv;
            lu.push_back(k);
            lv.push_back(loc[y]);
            lw.push_back(w[e]);
            fx.push_back(ow != i);
            gid.push_back(e);
            if (hint) lh.push_back(lhint(e, ow == i));  // (v42: -1 outside the subproblem; v48: the geometric bit)
          }
        }
      }
      const int m = (int)gid.size();
      g_cph[4] += (long long)((het_now() - t0) * 1e9);  // (v48, HET_PROF: the subproblem's making)
      bool any = false;
      for (int k = 0; k < m && !any; ++k) any = !fx[k];
      if (any) {
        kp.assign(m, 1);
        std::fill(st, st + 9, 0);
        const std::function<void()> rel = [&]() {
          vector<int>().swap(lu);
          vector<int>().swap(lv);
          vector<int>().swap(lh);
        };
        het_trim_impl((int)S.size(), m, lu.data(), lv.data(), lw.data(), qmask, limits, nthr, kp.data(), st, fx.data(),
                      hint ? lh.data() : nullptr, big ? &rel : nullptr);
        for (int k = 0; k < m; ++k) if (!fx[k]) alive[gid[k]] = kp[k];
        for (int k = 1; k < 9; ++k) my_st[k] += st[k];
      }
      for (int x : S) loc[x] = -1;
      long long own = 0;
      if (clog) for (int k = 0; k < m; ++k) own += !fx[k];
      if (big) {  // (the arrays of a large cell back now)
        vector<int>().swap(lu); vector<int>().swap(lv); vector<int>().swap(lh); vector<int>().swap(gid);
        vector<double>().swap(lw);
        vector<uint8_t>().swap(fx); vector<uint8_t>().swap(kp);
      }
      if (clog) {
        std::lock_guard<std::mutex> lk(mu);
        fprintf(stderr, "het_trim: cell %d (rank %d, colour %d): %d points, mean degree %.0f; subproblem %zu vertices %d "
                "edges, %lld its own; %d threads; %.3f s\n", i, rank[i], col[i], coff[i + 1] - coff[i],
                cdeg[i] / std::max(1.0, cpts[i]), S.size(), m, own, nthr < 0 ? -nthr : nthr, het_now() - t0);
      }
      my_v += (long long)S.size();
      my_e += m;
      my_mv = std::max<long long>(my_mv, (long long)S.size());
      my_me = std::max<long long>(my_me, m);
      my_t += het_now() - t0;
      {
        std::lock_guard<std::mutex> lk(mu);
        --left;
        --running;
        busy -= nthr < 0 ? -nthr : 1;
        for (int j : succ[i]) if (--npred[j] == 0) ready.push_back(j);
      }
      cv.notify_all();
    }
    std::lock_guard<std::mutex> lk(mu);
    for (int k = 1; k < 9; ++k) st_sum[k] += my_st[k];
    sub_v += my_v; sub_e += my_e; max_v = std::max(max_v, my_mv); max_e = std::max(max_e, my_me);
    sub_t += my_t;
    t_quiet = false;
  };
  if (T == 1) worker();
  else {
    vector<std::thread> pool;
    for (int t = 0; t < T; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }
  st_sum[0] = M;
  if (stats_out) for (int k = 0; k < 9; ++k) stats_out[k] = st_sum[k];
  info[3] = sub_v; info[4] = sub_e; info[5] = max_v; info[6] = max_e;
  info[9] = (long long)std::llround(sub_t * 1e6);
  info[10] = (long long)std::llround((het_now() - t_all) * 1e6);
  info[13] = wide;
  if (hprof) {
    long long kept = 0;
    for (int e = 0; e < M; ++e) kept += alive[e];
    fprintf(stderr, "het_trim: cells: %d cells (%lld before merging), %d colours, chain %lld, %d threads (%lld cells with all "
            "of them); vertices with neighbours %.2f x n (estimate %.2f), subproblem edges %.2f x M, largest %lld vertices "
            "%lld edges; subproblems %.3f s, wall %.3f s; kept %lld of %d\n", ncells, info[12], ncol, info[8], T, wide,
            (double)sub_v / n, halo_est, (double)sub_e / M, max_v, max_e, sub_t, het_now() - t_all, kept, M);
    fprintf(stderr, "het_trim: cells: geometric apexes (v48): %lld given to the subproblems' trimming, %lld static parts by "
            "them (all contexts so far)\n", g_geo_flag.load(), g_geo_hit.load());
    fprintf(stderr, "het_trim: cells: subproblems by phase (all threads, s): making %.3f sort+relabel %.3f weights %.3f "
            "bitsets %.3f main %.3f\n", g_cph[4] / 1e9, g_cph[0] / 1e9, g_cph[1] / 1e9, g_cph[2] / 1e9, g_cph[3] / 1e9);
  }
  out_info();
  return 0;
}
extern "C" int het_trim(int n, int M, const int* u, const int* v, const double* w, int qmask,
                        const int* limits, uint8_t* keep_out, long long* stats_out) {
  return het_trim2(n, M, u, v, w, qmask, limits, 1, keep_out, stats_out);
}

// edge list of a condensed distance matrix (scipy pdist order) below a threshold
// Edges of a condensed distance matrix (scipy pdist order) with value <= thr, in that order.  v28: both passes
// run on up to 8 threads over row ranges with equal numbers of entries; het_count_edges keeps the per-range counts
// (per calling thread) so that het_fill_edges on the same matrix and threshold writes without counting again.
namespace {
struct EdgeSplit {
  int n = -1;
  const double* D = nullptr;
  double thr = 0;
  vector<int> rb;
  vector<long long> cnt;
};
thread_local EdgeSplit g_split;
inline size_t row_start(int n, int i) { return (size_t)i * (2 * (size_t)n - i - 1) / 2; }
void count_split(int n, const double* D, double thr, EdgeSplit& S) {
  const size_t N = n >= 2 ? (size_t)n * (n - 1) / 2 : 0;
  int T = 1;
  if (N >= ((size_t)1 << 19)) T = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
  S.n = n; S.D = D; S.thr = thr;
  S.rb.assign(T + 1, n);
  S.rb[0] = 0;
  for (int p = 1, i = 0; p < T; ++p) {
    const size_t target = N / T * p;
    while (i < n && row_start(n, i) < target) ++i;
    S.rb[p] = i;
  }
  S.cnt.assign(T, 0);
  auto job = [&](int p) {
    long long m = 0;
    const size_t a = row_start(n, S.rb[p]), b = row_start(n, S.rb[p + 1]);
    for (size_t i = a; i < b; ++i) m += (D[i] <= thr);
    S.cnt[p] = m;
  };
  vector<std::thread> th;
  for (int p = 1; p < T; ++p) th.emplace_back(job, p);
  job(0);
  for (auto& t : th) t.join();
}
}  // namespace
extern "C" long long het_count_edges(int n, const double* D, double thr) {
  count_split(n, D, thr, g_split);
  long long m = 0;
  for (long long x : g_split.cnt) m += x;
  return m;
}
extern "C" long long het_fill_edges(int n, const double* D, double thr, int* r, int* c, double* v) {
  EdgeSplit& S = g_split;
  if (!(S.n == n && S.D == D && S.thr == thr)) count_split(n, D, thr, S);
  const int T = (int)S.cnt.size();
  vector<long long> off(T + 1, 0);
  for (int p = 0; p < T; ++p) off[p + 1] = off[p] + S.cnt[p];
  auto job = [&](int p) {
    long long k = off[p];
    size_t idx = row_start(n, S.rb[p]);
    for (int i = S.rb[p]; i < S.rb[p + 1]; ++i)
      for (int j = i + 1; j < n; ++j, ++idx)
        if (D[idx] <= thr) { r[k] = i; c[k] = j; v[k] = D[idx]; ++k; }
  };
  vector<std::thread> th;
  for (int p = 1; p < T; ++p) th.emplace_back(job, p);
  job(0);
  for (auto& t : th) t.join();
  S.n = -1;  // (the cached counts belong to one matrix: a later call counts again)
  return off[T];
}


// v28: the edges of a point cloud's Vietoris-Rips graph straight from the coordinates (no n x n matrix).
// X: n points in R^d, row-major.  The pairs i < j with |x_i - x_j| <= thr, in the order of the condensed matrix
// (row-major i < j), with the value scipy's pdist gives (squared coordinate differences summed in coordinate order,
// then sqrt; compiled without fused multiply-add), so the edge list equals hetpy.edges_below(pdist(X), n, thr).
// A uniform grid with cells of side >= thr on the (up to) three coordinates with the largest spread: the pairs
// within thr lie in neighbouring cells; every candidate pair is measured in full.  het_points_count counts the
// pairs per block of rows (blocks over threads) and keeps the grid; het_points_fill measures again and writes
// straight into the caller's arrays, so no copy of the edge list is held.
namespace {
__attribute__((optimize("fp-contract=off")))
inline double pdist_euclid(const double* a, const double* b, int d) {
  double s = 0.0;
  for (int t = 0; t < d; ++t) {
    const double q = a[t] - b[t];
    s += q * q;
  }
  return std::sqrt(s);
}

struct PointGrid {
  int n = -1, d = 0;
  const double* X = nullptr;
  double thr = 0;
  bool grid = false;
  int k = 0;
  vector<long long> ncell, cell;
  vector<int> start, pts;
  // v30: sparse cells (clustered data: a dense array of cells of side thr would be mostly empty, and enlarging the
  // cells multiplied the distances computed in the dense clusters).  The occupied cells' keys sorted in ukey, cell
  // c's points at pts[start[c], start[c + 1]), its occupied neighbour cells (including itself) at
  // nbr[nbs[c], nbs[c + 1]); cell[i] = the index of i's cell
  bool sparse = false;
  vector<long long> ukey;
  vector<int> nbs, nbr;
  vector<int> rb;            // row blocks (one per thread)
  vector<long long> cnt;     // pairs per block

  __attribute__((optimize("fp-contract=off")))
  void build(int n_, int d_, const double* X_, double thr_, int threads) {
    n = n_; d = d_; X = X_; thr = thr_;
    vector<double> lo(d, INF), hi(d, -INF);
    for (int i = 0; i < n; ++i)
      for (int t = 0; t < d; ++t) {
        const double x = X[(size_t)i * d + t];
        if (std::isfinite(x)) { lo[t] = std::min(lo[t], x); hi[t] = std::max(hi[t], x); }
      }
    vector<int> axes;
    for (int t = 0; t < d; ++t) if (hi[t] > lo[t]) axes.push_back(t);
    std::sort(axes.begin(), axes.end(), [&](int p, int q) {
      return hi[p] - lo[p] > hi[q] - lo[q] || (hi[p] - lo[p] == hi[q] - lo[q] && p < q);
    });
    if (axes.size() > 3) axes.resize(3);
    k = (int)axes.size();
    grid = k > 0 && std::isfinite(thr) && thr > 0;
    double side = thr;
    ncell.assign(k, 1);
    sparse = false;
    if (grid) {  // cells of side thr; more than 4n + 64 of them: only the occupied ones (v30; v28-v29 made them larger)
      double tot = 1;
      for (int a = 0; a < k; ++a) tot *= std::floor((hi[axes[a]] - lo[axes[a]]) / side) + 1;
      sparse = tot > 4.0 * n + 64 && !std::getenv("HET_DENSE_GRID");
      for (int it = 0; it < 200; ++it) {  // (dense: at most 4n + 64 cells; sparse: keys below 2^62)
        double t2 = 1;
        for (int a = 0; a < k; ++a) t2 *= std::floor((hi[axes[a]] - lo[axes[a]]) / side) + 1;
        if (sparse ? t2 < 4.6e18 : t2 <= 4.0 * n + 64) break;
        side *= 1.5;
      }
      for (int a = 0; a < k; ++a) ncell[a] = (long long)std::floor((hi[axes[a]] - lo[axes[a]]) / side) + 1;
    }
    long long C = 1;
    if (grid && !sparse) for (int a = 0; a < k; ++a) C *= ncell[a];
    // cell of every point; a point with a non-finite grid coordinate gets none (its distances are nan or inf)
    cell.assign(n, -1);
    for (int i = 0; i < n; ++i) {
      long long id = 0;
      bool ok = true;
      for (int a = 0; a < k && grid; ++a) {
        const double x = X[(size_t)i * d + axes[a]];
        if (!std::isfinite(x)) { ok = false; break; }
        long long q = (long long)std::floor((x - lo[axes[a]]) / side);
        q = std::max(0LL, std::min(ncell[a] - 1, q));
        id = id * ncell[a] + q;
      }
      if (ok) cell[i] = grid ? id : 0;
    }
    if (sparse) {  // occupied cells: keys sorted, points grouped by cell (increasing i within a cell)
      vector<std::pair<long long, int>> kp;
      kp.reserve(n);
      for (int i = 0; i < n; ++i) if (cell[i] >= 0) kp.push_back({cell[i], i});
      std::sort(kp.begin(), kp.end());
      ukey.clear();
      start.clear();
      pts.resize(kp.size());
      for (size_t t = 0; t < kp.size(); ++t) {
        if (!t || kp[t].first != kp[t - 1].first) { ukey.push_back(kp[t].first); start.push_back((int)t); }
        pts[t] = kp[t].second;
        cell[kp[t].second] = (long long)ukey.size() - 1;
      }
      start.push_back((int)kp.size());
      const int U = (int)ukey.size();
      nbs.assign(U + 1, 0);
      nbr.clear();
      vector<long long> nb2, nx2;
      for (int c = 0; c < U; ++c) {  // the occupied cells among the 3^k cells around c
        long long rem = ukey[c];
        long long coord[3] = {0, 0, 0};
        for (int a = k - 1; a >= 0; --a) { coord[a] = rem % ncell[a]; rem /= ncell[a]; }
        nb2.assign(1, 0);
        for (int a = 0; a < k; ++a) {
          nx2.clear();
          for (long long base : nb2)
            for (int dl = -1; dl <= 1; ++dl) {
              const long long q = coord[a] + dl;
              if (q >= 0 && q < ncell[a]) nx2.push_back(base * ncell[a] + q);
            }
          nb2.swap(nx2);
        }
        for (long long key : nb2) {
          auto it = std::lower_bound(ukey.begin(), ukey.end(), key);
          if (it != ukey.end() && *it == key) nbr.push_back((int)(it - ukey.begin()));
        }
        nbs[c + 1] = (int)nbr.size();
      }
    } else {
    start.assign(C + 1, 0);
    for (int i = 0; i < n; ++i) if (cell[i] >= 0) ++start[cell[i] + 1];
    for (long long q = 0; q < C; ++q) start[q + 1] += start[q];
    pts.resize(start[C]);
    {
      vector<int> fill(start.begin(), start.end() - 1);
      for (int i = 0; i < n; ++i) if (cell[i] >= 0) pts[fill[cell[i]]++] = i;  // increasing i within a cell
    }
    }
    int T = threads > 0 ? threads : (int)std::max(1u, std::thread::hardware_concurrency());
    if (n < 2048) T = 1;
    T = std::max(1, std::min(T, 16));
    rb.assign(T + 1, n);
    rb[0] = 0;
    for (int p = 1; p < T; ++p) rb[p] = (int)((long long)n * p / T);
    cnt.assign(T, 0);
  }

  // the pairs (i, j > i) of row i within thr, sorted by j
  __attribute__((optimize("fp-contract=off")))
  void row_pairs(int i, vector<std::pair<int, double>>& row, vector<long long>& nb, vector<long long>& nx) const {
    row.clear();
    const double* xi = X + (size_t)i * d;
    if (cell[i] < 0 || !grid) {
      if (cell[i] < 0 && thr != INF) return;  // nan / inf distances only
      if (!grid && cell[i] >= 0) {
        for (int t = 0; t < (int)pts.size(); ++t) {
          const int j = pts[t];
          if (j <= i) continue;
          const double dv = pdist_euclid(xi, X + (size_t)j * d, d);
          if (dv <= thr) row.push_back({j, dv});
        }
      } else {
        for (int j = i + 1; j < n; ++j) {
          const double dv = pdist_euclid(xi, X + (size_t)j * d, d);
          if (dv <= thr) row.push_back({j, dv});
        }
        std::sort(row.begin(), row.end());
        return;
      }
    } else if (sparse) {
      const int c = (int)cell[i];
      for (int t2 = nbs[c]; t2 < nbs[c + 1]; ++t2) {
        const int q = nbr[t2];
        for (int t = start[q]; t < start[q + 1]; ++t) {
          const int j = pts[t];
          if (j <= i) continue;
          const double dv = pdist_euclid(xi, X + (size_t)j * d, d);
          if (dv <= thr) row.push_back({j, dv});
        }
      }
    } else {
      nb.assign(1, 0);
      long long rem = cell[i];
      long long coord[3] = {0, 0, 0};
      for (int a = k - 1; a >= 0; --a) { coord[a] = rem % ncell[a]; rem /= ncell[a]; }
      for (int a = 0; a < k; ++a) {
        nx.clear();
        for (long long base : nb)
          for (int dl = -1; dl <= 1; ++dl) {
            const long long q = coord[a] + dl;
            if (q >= 0 && q < ncell[a]) nx.push_back(base * ncell[a] + q);
          }
        nb.swap(nx);
      }
      for (long long q : nb)
        for (int t = start[q]; t < start[q + 1]; ++t) {
          const int j = pts[t];
          if (j <= i) continue;
          const double dv = pdist_euclid(xi, X + (size_t)j * d, d);
          if (dv <= thr) row.push_back({j, dv});
        }
    }
    if (thr == INF)  // points without a cell: their distances are nan or inf
      for (int j = i + 1; j < n; ++j)
        if (cell[j] < 0) {
          const double dv = pdist_euclid(xi, X + (size_t)j * d, d);
          if (dv <= thr) row.push_back({j, dv});
        }
    std::sort(row.begin(), row.end());
  }

  template <class F>
  void for_blocks(F f) {
    const int T = (int)cnt.size();
    vector<std::thread> th;
    for (int p = 1; p < T; ++p) th.emplace_back(f, p);
    f(0);
    for (auto& t : th) t.join();
  }
};
thread_local PointGrid g_pg;

// v48: the edges of a point cloud in a spatial order.  The points renumbered by the Morton key of their cell in a grid
// of side thr (the same <= 3 axes of largest spread as PointGrid; ties in input order), their coordinates copied in
// that order (all d of them, contiguous per cell); a point's pairs are then its own cell's later points and the points
// of the neighbouring cells with larger keys, read in increasing order: so every row comes out sorted, with no sort,
// and the threads write disjoint rows.  Values as pdist (pdist_euclid's sums, no fused multiply-add;
// four pairs at a time with the same operations).  het_points' coordinates were read by index (a cache miss per
// candidate in a shuffled cloud): 200-250 ns per edge on one thread; this 25-40.  Finite coordinates and threshold
// only (else the caller uses het_points).
namespace {
struct SortedPoints {
  int n = -1, d = 0, k = 0;
  double thr = -1;
  vector<int> perm;            // perm[new] = old
  vector<double> xs;           // xs[t * n + p]: coordinate t of point p (new labels)
  vector<int> start;           // occupied cell c's points at [start[c], start[c + 1])
  vector<int> hoff, hs;        // occupied cells with key >= c's among its 3^k neighbours, increasing: hs[hoff[c]..]
  vector<int> foff, fs;        // (want_full) all of its occupied neighbours, itself included, increasing
  vector<int> gcell;           // (want_full) the occupied cell of every point
  bool want_full = false;
  vector<int> rb;              // per thread: occupied cells [rb[t], rb[t + 1])
  vector<long long> off;       // rows' offsets after the count (n + 1)
  int T = 1;

  static uint64_t spread(uint64_t q, int k) {  // the bits of q at every k-th place
#ifdef __BMI2__
    if (het_fast_pext && k >= 1 && k <= 3) {  // (v49: one PDEP; the same bits as the loop below)
      static const uint64_t msk[4] = {0, ~0ULL, 0x5555555555555555ULL, 0x9249249249249249ULL};
      const uint64_t lim = k == 1 ? ~0ULL : ((1ULL << (64 / k)) - 1);
      return _pdep_u64(q & lim, msk[k]);
    }
#endif
    uint64_t r = 0;
    for (int b = 0; b < 64 / k; ++b) r |= ((q >> b) & 1ULL) << (b * k);
    return r;
  }

  // v49: the bounds, keys, copy and stencils on several threads, the sort a stable radix sort on the keys' significant
  // bits (the same order as v48's comparison sort by key, then input order), the neighbour cells found in a hash table
  // of the occupied cells' keys (v48: a binary search each, 74% of the build at 10^6 points); the same perm, rows and
  // stencils as v48
  __attribute__((optimize("fp-contract=off")))
  bool build(int n_, int d_, const double* X, double thr_, int threads, bool order_only = false) {
    n = n_; d = d_; thr = thr_;
    if (n < 1 || d < 1 || !std::isfinite(thr) || !(thr > 0)) return false;
    T = threads > 0 ? threads : (int)std::max(1u, std::thread::hardware_concurrency());
    if (n < 4096) T = 1;
    T = std::max(1, std::min(T, 16));
    const int TB = n < 16384 ? 1 : T;  // threads for the build's passes
    auto prange = [&](int t, int m, int& a, int& b) { a = (int)((long long)m * t / TB); b = (int)((long long)m * (t + 1) / TB); };
    vector<double> lo(d, INF), hi(d, -INF);
    {
      vector<double> tlo((size_t)TB * d, INF), thi((size_t)TB * d, -INF);
      vector<char> bad(TB, 0);
      het_par(TB, [&](int t) {
        int a, b;
        prange(t, n, a, b);
        double* l = &tlo[(size_t)t * d];
        double* h = &thi[(size_t)t * d];
        for (int i = a; i < b; ++i)
          for (int q = 0; q < d; ++q) {
            const double x = X[(size_t)i * d + q];
            if (!std::isfinite(x)) { bad[t] = 1; return; }
            l[q] = std::min(l[q], x); h[q] = std::max(h[q], x);
          }
      });
      for (int t = 0; t < TB; ++t) {
        if (bad[t]) return false;
        for (int q = 0; q < d; ++q) { lo[q] = std::min(lo[q], tlo[(size_t)t * d + q]); hi[q] = std::max(hi[q], thi[(size_t)t * d + q]); }
      }
    }
    vector<int> axes;
    for (int t = 0; t < d; ++t) if (hi[t] > lo[t]) axes.push_back(t);
    std::sort(axes.begin(), axes.end(), [&](int p, int q) {
      return hi[p] - lo[p] > hi[q] - lo[q] || (hi[p] - lo[p] == hi[q] - lo[q] && p < q);
    });
    if (axes.size() > 3) axes.resize(3);
    k = (int)axes.size();
    const int kk = std::max(k, 1);
    const int bits = 63 / kk;  // per axis
    double side = thr;
    vector<long long> nc(std::max(k, 1), 1);
    for (int it = 0; it < 400; ++it) {
      bool fits = true;
      for (int a = 0; a < k; ++a) {
        nc[a] = (long long)std::floor((hi[axes[a]] - lo[axes[a]]) / side) + 1;
        if (nc[a] >= (1LL << std::min(bits, 62))) fits = false;
      }
      if (fits) break;
      side *= 1.5;
    }
    vector<uint64_t> key(n);
    vector<uint32_t> qv(order_only ? 0 : (size_t)n * kk, 0);
    het_par(TB, [&](int t) {
      int a0, b0;
      prange(t, n, a0, b0);
      for (int i = a0; i < b0; ++i) {
        uint64_t km = 0;
        for (int a = 0; a < k; ++a) {
          long long q = (long long)std::floor((X[(size_t)i * d + axes[a]] - lo[axes[a]]) / side);
          q = std::max(0LL, std::min(nc[a] - 1, q));
          if (!order_only) qv[(size_t)i * kk + a] = (uint32_t)q;
          km |= spread((uint64_t)q, kk) << a;
        }
        key[i] = km;
      }
    });
    // stable LSD radix sort of the indices by key (11-bit digits over the significant bits): ties keep input order
    perm.resize(n);
    {
      uint64_t mx = 0;
      for (int i = 0; i < n; ++i) mx |= key[i];
      const int nb = mx ? 64 - __builtin_clzll(mx) : 0;
      vector<int> tmp(n);
      for (int i = 0; i < n; ++i) perm[i] = i;
      int* src = perm.data();
      int* dst = tmp.data();
      vector<int> cnt(2049);
      for (int sh = 0; sh < nb; sh += 11) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < n; ++i) ++cnt[((key[src[i]] >> sh) & 2047) + 1];
        for (int b = 0; b < 2048; ++b) cnt[b + 1] += cnt[b];
        for (int i = 0; i < n; ++i) { const int x = src[i]; dst[cnt[(key[x] >> sh) & 2047]++] = x; }
        std::swap(src, dst);
      }
      if (src != perm.data()) std::memcpy(perm.data(), src, sizeof(int) * (size_t)n);
    }
    if (order_only) return true;  // (v49: het_points_order wants the order only)
    xs.resize((size_t)d * n);
    het_par(TB, [&](int t) {
      int a, b;
      prange(t, n, a, b);
      for (int p = a; p < b; ++p)
        for (int q = 0; q < d; ++q) xs[(size_t)q * n + p] = X[(size_t)perm[p] * d + q];
    });
    vector<uint64_t> ukey;
    vector<int> rep;  // a point of each occupied cell (its grid coordinates)
    start.clear();
    for (int p = 0; p < n; ++p)
      if (!p || key[perm[p]] != key[perm[p - 1]]) { ukey.push_back(key[perm[p]]); start.push_back(p); rep.push_back(perm[p]); }
    start.push_back(n);
    const int U = (int)ukey.size();
    // the occupied cells' keys in an open-addressing table (key -> cell)
    int hb = 1;
    while ((1LL << hb) < 2LL * U + 2) ++hb;
    const uint64_t hmask = (uint64_t(1) << hb) - 1;
    vector<uint64_t> hkey;
    vector<int> hval;
    auto hslot = [&](uint64_t km) { return (size_t)((km * 0x9E3779B97F4A7C15ULL) >> (64 - hb)) & hmask; };
    auto make_hash = [&]() {
      hkey.assign((size_t)hmask + 1, ~uint64_t(0));
      hval.assign((size_t)hmask + 1, -1);
      for (int c = 0; c < U; ++c) {
        size_t h = hslot(ukey[c]);
        while (hval[h] >= 0) h = (h + 1) & hmask;
        hkey[h] = ukey[c];
        hval[h] = c;
      }
    };
    auto hfind = [&](uint64_t km) -> int {
      size_t h = hslot(km);
      while (hval[h] >= 0) {
        if (hkey[h] == km) return hval[h];
        h = (h + 1) & hmask;
      }
      return -1;
    };
    // the occupied cells as a bitmap of the grid in row-major order with a rank per word (a few MB, cache friendly):
    // a neighbour is one bit test, and an occupied one its rank's cell (the hash probes' misses were most of the
    // stencils at 10^6 points); the hash table for grids over 2^31 cells
    long long gcells = 1;
    for (int a = 0; a < k && gcells <= (1LL << 31); ++a) gcells *= nc[a];
    long long gstride[3] = {1, 1, 1};
    const bool dense_g = k > 0 && gcells <= (1LL << 31);
    vector<word> gbit;
    vector<int> grank, gcell_of;
    if (!dense_g) make_hash();
    else {
      for (int a = 1; a < k; ++a) gstride[a] = gstride[a - 1] * nc[a - 1];
      const size_t nw = (size_t)((gcells + 63) >> 6);
      gbit.assign(nw, 0);
      vector<long long> gpos(U);
      for (int c = 0; c < U; ++c) {
        long long gi = 0;
        for (int a = 0; a < k; ++a) gi += (long long)qv[(size_t)rep[c] * kk + a] * gstride[a];
        gpos[c] = gi;
        gbit[(size_t)(gi >> 6)] |= word(1) << (gi & 63);
      }
      grank.assign(nw + 1, 0);
      for (size_t w = 0; w < nw; ++w) grank[w + 1] = grank[w] + pc(gbit[w]);
      gcell_of.assign(U, -1);
      for (int c = 0; c < U; ++c) {
        const long long gi = gpos[c];
        gcell_of[grank[(size_t)(gi >> 6)] + pc(gbit[(size_t)(gi >> 6)] & ((word(1) << (gi & 63)) - 1))] = c;
      }
    }
    // per cell its occupied neighbours, on threads: counted first, then written into the lists at their offsets (v49:
    // no array of 27 slots per cell: 30 MB at 10^6 points that the process kept)
    const int tot = k == 0 ? 1 : (k == 1 ? 3 : (k == 2 ? 9 : 27));
    vector<int> nbn(U), nbh(U);  // all neighbours; the first with key >= own
    auto neigh = [&](int c, int* nb) -> int {  // c's occupied neighbours (want_full: all; else key >= own), increasing
      int m = 0;
      long long q[3] = {0, 0, 0};
      for (int a = 0; a < k; ++a) q[a] = qv[(size_t)rep[c] * kk + a];
      for (int mm0 = 0; mm0 < tot; ++mm0) {
        int mm = mm0;
        uint64_t km = 0;
        long long gi = 0;
        bool in = true;
        for (int a = 0; a < k; ++a) {
          const long long qa = q[a] + (mm % 3) - 1;
          mm /= 3;
          if (qa < 0 || qa >= nc[a]) { in = false; break; }
          if (dense_g) gi += qa * gstride[a];
          else km |= spread((uint64_t)qa, kk) << a;
        }
        if (!in) continue;
        int f;
        if (dense_g) {
          const word bw = gbit[(size_t)(gi >> 6)], bm = word(1) << (gi & 63);
          if (!(bw & bm)) continue;
          f = gcell_of[grank[(size_t)(gi >> 6)] + pc(bw & (bm - 1))];
          if (!want_full && f < c) continue;  // (keys increase with the cell index: key < own <=> f < c)
        } else {
          if (!want_full && km < ukey[c]) continue;
          f = hfind(km);
        }
        if (f >= 0) nb[m++] = f;
      }
      std::sort(nb, nb + m);
      return m;
    };
    const int TS = U < 4096 ? 1 : TB;
    auto crange = [&](int t, int& c0_, int& c1_) {
      if (TS == 1) { c0_ = 0; c1_ = t == 0 ? U : 0; } else prange(t, U, c0_, c1_);
    };
    het_par(TS, [&](int t) {
      int c0_, c1_, nb[27];
      crange(t, c0_, c1_);
      for (int c = c0_; c < c1_; ++c) {
        const int m = neigh(c, nb);
        nbn[c] = m;
        nbh[c] = (int)(std::lower_bound(nb, nb + m, c) - nb);
      }
    });
    hoff.assign(U + 1, 0);
    if (want_full) foff.assign(U + 1, 0);
    for (int c = 0; c < U; ++c) {
      hoff[c + 1] = hoff[c] + (want_full ? nbn[c] - nbh[c] : nbn[c]);
      if (want_full) foff[c + 1] = foff[c] + nbn[c];
    }
    hs.assign(hoff[U], 0);
    if (want_full) fs.assign(foff[U], 0);
    het_par(TS, [&](int t) {
      int c0_, c1_, nb[27];
      crange(t, c0_, c1_);
      for (int c = c0_; c < c1_; ++c) {
        const int m = neigh(c, nb);
        if (want_full) {
          std::copy(nb, nb + m, fs.begin() + foff[c]);
          std::copy(nb + nbh[c], nb + m, hs.begin() + hoff[c]);
        } else std::copy(nb, nb + m, hs.begin() + hoff[c]);
      }
    });
    if (want_full) {
      gcell.resize(n);
      for (int c = 0; c < U; ++c) for (int p = start[c]; p < start[c + 1]; ++p) gcell[p] = c;
    }
    // Even one occupied cell can have millions of pairs. Split these by
    // rows below, leaving the cell partition of the streaming trimmer intact.
    if (!want_full && n >= 1024 && n < 4096 && U <= n / 32)
      T = std::clamp(threads > 0 ? threads : (int)std::thread::hardware_concurrency(), 1, 8);
    rb.assign(T + 1, U);
    rb[0] = 0;
    for (int t = 1; t < T; ++t)  // by points
      rb[t] = (int)(std::upper_bound(start.begin(), start.end() - 1, (int)((long long)n * t / T)) - start.begin());
    for (int t = 1; t <= T; ++t) rb[t] = std::max(rb[t], rb[t - 1]);
    return true;
  }

  // row p's pairs (q > p within thr, increasing q): f(q, value)
  template <class F>
  void row(int c, int p, F&& f) const { row_if(c, p, [](int) { return true; }, f); }
  // v49: the same, the neighbour cells for which keep(cell) is false skipped (their pairs are not wanted)
  template <class K, class F>
  __attribute__((optimize("fp-contract=off")))
  void row_if(int c, int p, K&& keep, F&& f) const {
    const double t2 = thr * thr * (1 + 1e-12);
#ifdef __AVX2__
    const __m256d vt2 = _mm256_set1_pd(t2);
#endif
    for (int h = hoff[c]; h < hoff[c + 1]; ++h) {
      const int c2 = hs[h];
      if (!keep(c2)) continue;
      int j = c2 == c ? p + 1 : start[c2];
      const int b1 = start[c2 + 1];
#ifdef __AVX2__
      for (; j + 4 <= b1; j += 4) {
        __m256d sm = _mm256_setzero_pd();
        for (int t = 0; t < d; ++t) {
          const __m256d dq = _mm256_sub_pd(_mm256_set1_pd(xs[(size_t)t * n + p]), _mm256_loadu_pd(&xs[(size_t)t * n + j]));
          sm = _mm256_add_pd(sm, _mm256_mul_pd(dq, dq));
        }
        int mk = _mm256_movemask_pd(_mm256_cmp_pd(sm, vt2, _CMP_LE_OQ));
        if (mk) {
          alignas(32) double sv[4];
          _mm256_store_pd(sv, sm);
          for (; mk; mk &= mk - 1) {
            const int l = __builtin_ctz(mk);
            const double dv = std::sqrt(sv[l]);
            if (dv <= thr) f(j + l, dv);
          }
        }
      }
#endif
      for (; j < b1; ++j) {
        double sm = 0.0;
        for (int t = 0; t < d; ++t) {
          const double dq = xs[(size_t)t * n + p] - xs[(size_t)t * n + j];
          sm += dq * dq;
        }
        if (sm <= t2) {
          const double dv = std::sqrt(sm);
          if (dv <= thr) f(j, dv);
        }
      }
    }
  }

  // (want_full) point p's pairs with every other point within thr: f(q, value), in increasing q
  template <class F>
  __attribute__((optimize("fp-contract=off")))
  void row_full(int p, F&& f) const {
    const int c = gcell[p];
    const double t2 = thr * thr * (1 + 1e-12);
    for (int h = foff[c]; h < foff[c + 1]; ++h) {
      const int c2 = fs[h];
      const int b0 = start[c2], b1 = start[c2 + 1];
      int j = b0;
#ifdef __AVX2__
      const __m256d vt2 = _mm256_set1_pd(t2);
      for (; j + 4 <= b1; j += 4) {
        __m256d sm = _mm256_setzero_pd();
        for (int t = 0; t < d; ++t) {
          const __m256d dq = _mm256_sub_pd(_mm256_set1_pd(xs[(size_t)t * n + p]), _mm256_loadu_pd(&xs[(size_t)t * n + j]));
          sm = _mm256_add_pd(sm, _mm256_mul_pd(dq, dq));
        }
        int mk = _mm256_movemask_pd(_mm256_cmp_pd(sm, vt2, _CMP_LE_OQ));
        if (mk) {
          alignas(32) double sv[4];
          _mm256_store_pd(sv, sm);
          for (; mk; mk &= mk - 1) {
            const int l = __builtin_ctz(mk);
            if (j + l == p) continue;
            const double dv = std::sqrt(sv[l]);
            if (dv <= thr) f(j + l, dv);
          }
        }
      }
#endif
      for (; j < b1; ++j) {
        if (j == p) continue;
        double sm = 0.0;
        for (int t = 0; t < d; ++t) {
          const double dq = xs[(size_t)t * n + p] - xs[(size_t)t * n + j];
          sm += dq * dq;
        }
        if (sm <= t2) {
          const double dv = std::sqrt(sm);
          if (dv <= thr) f(j, dv);
        }
      }
    }
  }

  // In a dense cloud, interleave small blocks of rows across threads. The
  // output offset of a row is independent of which thread counts or fills it.
  template <class F>
  void edge_rows(F f) const {
    const bool split = T > 1 && start.size() - 1 <= (size_t)n / 32;
    for_threads([&](int t) {
      if (!split) {
        for (int c = rb[t]; c < rb[t + 1]; ++c)
          for (int p = start[c]; p < start[c + 1]; ++p) f(c, p);
        return;
      }
      constexpr int block = 32;
      int c = 0;
      for (int lo = t * block; lo < n; lo += T * block)
        for (int p = lo; p < std::min(n, lo + block); ++p) {
          while (p >= start[c + 1]) ++c;
          f(c, p);
        }
    });
  }

  template <class F>
  void for_threads(F f) const {
    if (T == 1) { f(0); return; }
    vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(f, t);
    f(0);
    for (auto& x : th) x.join();
  }
};
thread_local SortedPoints g_sp;
}  // namespace

// v48: count the edges of X in a spatial order and give the order (perm[new] = old; X[perm] is the cloud the edges
// of het_points_sorted_fill refer to).  Returns the number of edges, or -1 when the coordinates or the threshold are
// not all finite (then use het_points_count / het_points_fill).
extern "C" long long het_points_sorted_count(int n, int d, const double* X, double thr, int threads, int* perm_out) {
  SortedPoints& G = g_sp;
  G.n = -1;
  if (!G.build(n, d, X, thr, threads)) { G.n = -1; return -1; }
  G.off.assign((size_t)n + 1, 0);
  G.edge_rows([&](int c, int p) {
    long long m = 0;
    G.row(c, p, [&](int, double) { ++m; });
    G.off[(size_t)p + 1] = m;
  });
  for (int p = 0; p < n; ++p) G.off[(size_t)p + 1] += G.off[p];
  if (perm_out) std::memcpy(perm_out, G.perm.data(), sizeof(int) * (size_t)n);
  return G.off[n];
}
// H0 only. Count the full graph for diagnostics, but let sorted_fill write
// just a light prefix. The caller must check connectivity and retry with
// the full threshold if necessary. Grid and floating-point distances stay
// identical to the ordinary path. The smaller radius only filters pairs.
extern "C" long long het_h0_prefix_count(int n, int d, const double* X, double thr, double radius,
                                        int threads, long long* count) {
  SortedPoints& G = g_sp;
  G.n = -1;
  if (!(radius > 0 && radius < thr) || !G.build(n, d, X, thr, threads)) { G.n = -1; return -1; }
  vector<long long> full(n, 0);
  G.off.assign((size_t)n + 1, 0);
  G.edge_rows([&](int c, int p) {
    long long m = 0, light = 0;
    G.row(c, p, [&](int, double v) { ++m; light += v <= radius; });
    full[p] = m;
    G.off[(size_t)p + 1] = light;
  });
  *count = 0;
  for (int p = 0; p < n; ++p) {
    *count += full[p];
    G.off[(size_t)p + 1] += G.off[p];
  }
  if (G.off[n] > *count / 3) {
    // Dense clusters often need a bridge well beyond the guessed radius.
    // Reuse the full counts rather than paying for a large failed prefix.
    for (int p = 0; p < n; ++p) G.off[(size_t)p + 1] = G.off[p] + full[p];
  } else {
    G.thr = radius;
  }
  return G.off[n];
}
// v48: an edge list renumbered: vertex x becomes inv[x]; the edges written (lower end first) in the order of an edge list
// (rows, then columns, increasing): a counting sort by row, then each row's few entries sorted.  For graphs without
// coordinates, renumbered cell by cell (hetph): a cell's vertices, their incident lists and their edges then lie
// together for the cells' trimming, as the spatial order does for point clouds.  The values move with their edges.
// order_out[k] = the input index of output edge k.  Returns 0, or -1 for a vertex out of range.
extern "C" int het_relabel_edges(int n, long long M, const int* r, const int* c, const double* v, const int* inv,
                                 int* r_out, int* c_out, double* v_out, long long* order_out) {
  vector<long long> off((size_t)n + 1, 0);
  for (long long e = 0; e < M; ++e) {
    if (r[e] < 0 || r[e] >= n || c[e] < 0 || c[e] >= n) return -1;
    ++off[(size_t)std::min(inv[r[e]], inv[c[e]]) + 1];
  }
  for (int x = 0; x < n; ++x) off[(size_t)x + 1] += off[x];
  vector<long long> pos(off.begin(), off.end() - 1);
  vector<long long> ord(M);
  for (long long e = 0; e < M; ++e) ord[pos[std::min(inv[r[e]], inv[c[e]])]++] = e;
  for (int x = 0; x < n; ++x) {
    auto hi_of = [&](long long e) { return std::max(inv[r[e]], inv[c[e]]); };
    std::sort(ord.begin() + off[x], ord.begin() + off[(size_t)x + 1],
              [&](long long a, long long b) { const int ha = hi_of(a), hb = hi_of(b); return ha < hb || (ha == hb && a < b); });
  }
  for (long long k = 0; k < M; ++k) {
    const long long e = ord[k];
    const int a = inv[r[e]], b = inv[c[e]];
    r_out[k] = std::min(a, b);
    c_out[k] = std::max(a, b);
    v_out[k] = v[e];
    if (order_out) order_out[k] = e;
  }
  return 0;
}
// v48: only the spatial order (perm[new] = old) of het_points_sorted_count, without counting the edges.  Returns 0, or
// -1 for coordinates or a threshold not finite.
extern "C" int het_points_order(int n, int d, const double* X, double thr, int* perm_out) {
  SortedPoints G;
  if (!G.build(n, d, X, thr, 1, true)) return -1;
  std::memcpy(perm_out, G.perm.data(), sizeof(int) * (size_t)n);
  return 0;
}
// v49: the same order, built on threads (0 = all hardware threads)
extern "C" int het_points_order2(int n, int d, const double* X, double thr, int threads, int* perm_out) {
  SortedPoints G;
  if (!G.build(n, d, X, thr, threads, true)) return -1;
  std::memcpy(perm_out, G.perm.data(), sizeof(int) * (size_t)n);
  return 0;
}
// rows (new labels, increasing), then columns increasing: the condensed order of X[perm]
extern "C" long long het_points_sorted_fill(int* r, int* c, double* v) {
  SortedPoints& G = g_sp;
  if (G.n < 0) return -1;
  G.edge_rows([&](int cc, int p) {
    long long k = G.off[p];
    G.row(cc, p, [&](int q, double val) { r[k] = p; c[k] = q; v[k] = val; ++k; });
  });
  const long long M = G.off[G.n];
  // release (the next count builds anew)
  vector<double>().swap(G.xs);
  vector<long long>().swap(G.off);
  G.n = -1;
  return M;
}
}  // namespace

extern "C" long long het_points_count(int n, int d, const double* X, double thr, int threads) {
  PointGrid& G = g_pg;
  G.n = -1;
  if (n < 2 || !(thr >= 0)) {
    G.build(std::max(n, 0), d, X, -1.0, 1);
    G.cnt.assign(1, 0);
    G.n = n;
    return 0;
  }
  G.build(n, d, X, thr, threads);
  G.for_blocks([&](int p) {
    vector<std::pair<int, double>> row;
    vector<long long> nb, nx;
    long long m = 0;
    for (int i = G.rb[p]; i < G.rb[p + 1]; ++i) { G.row_pairs(i, row, nb, nx); m += (long long)row.size(); }
    G.cnt[p] = m;
  });
  long long M = 0;
  for (long long x : G.cnt) M += x;
  return M;
}
// v40: compact cells of at most N vertices from the graph alone (no coordinates; for het_trim_cells).  A sparse
// skeleton first: every vertex's K shortest edges (a bounded heap per vertex over one pass of the edges; the union,
// so adjacency lists of about 2K); its hop levels are about one neighbour spacing thick, where the full graph's are
// one threshold thick, and a search costs K / (mean degree) of one on the full graph.  Then, as the coordinate cells
// halve a set at the median of its widest coordinate, a set is halved by hop distances (below) until a part has at
// most N vertices; cells numbered in the order of the halving tree (depth first).  The result does not depend on the
// threads (the heaps by vertex, the two halves of a set side by side).  Returns the number of cells.
extern "C" int het_graph_cells(int n, int M, const int* u, const int* v, const double* w, int N, int K, int threads,
                               int* cell_out) {
  if (n <= 0) return 0;
  N = std::max(N, 1);
  K = std::max(1, std::min(K, 64));
  int T = threads < 0 ? -threads : threads;
  if (T == 0) T = (int)std::thread::hardware_concurrency();
  T = std::max(1, std::min(T, 64));
  if (n < 4 * N && threads >= 0) T = std::min(T, 2);
  const bool glog = std::getenv("HET_CELLS_LOG") != nullptr;
  const double tg0 = het_now();
  // the K shortest edges of every vertex: a max-heap of (value, neighbour) per vertex; ties keep the earlier edge
  // (lim[x] = the largest kept value once x's heap is full, +inf before: most offers end at that one compact read)
  vector<int> hn((size_t)n * K), hc(n, 0);
  vector<double> hw((size_t)n * K), lim(n, INF);
  auto offer = [&](int x, int y, double val) {
    if (!(val < lim[x])) return;
    double* W = hw.data() + (size_t)x * K;
    int* Y = hn.data() + (size_t)x * K;
    int c = hc[x];
    if (c < K) {  // sift up
      int i = c;
      hc[x] = c + 1;
      while (i > 0) {
        const int par = (i - 1) / 2;
        if (!(W[par] < val)) break;
        W[i] = W[par]; Y[i] = Y[par];
        i = par;
      }
      W[i] = val; Y[i] = y;
      if (c + 1 == K) lim[x] = W[0];
    } else {  // replace the largest, sift down
      int i = 0;
      for (;;) {
        int ch = 2 * i + 1;
        if (ch >= K) break;
        if (ch + 1 < K && W[ch + 1] > W[ch]) ++ch;
        if (!(W[ch] > val)) break;
        W[i] = W[ch]; Y[i] = Y[ch];
        i = ch;
      }
      W[i] = val; Y[i] = y;
      lim[x] = W[0];
    }
  };
  {  // (thread t takes the vertices of its range: every heap sees its edges in the input's order)
    auto pass = [&](int t) {
      const int x0 = (int)((long long)n * t / T), x1 = (int)((long long)n * (t + 1) / T);
      for (int e = 0; e < M; ++e) {
        const int a = u[e], b = v[e];
        if (a == b) continue;
        if (a >= x0 && a < x1) offer(a, b, w[e]);
        if (b >= x0 && b < x1) offer(b, a, w[e]);
      }
    };
    if (T == 1 || M < 100000) { for (int t = 0; t < T; ++t) pass(t); }
    else {
      vector<std::thread> pool;
      for (int t = 1; t < T; ++t) pool.emplace_back(pass, t);
      pass(0);
      for (auto& th : pool) th.join();
    }
  }
  const double tg05 = het_now();
  // the skeleton, symmetric (CSR; a pair chosen from both ends appears twice in a list: harmless for the searches)
  vector<int> off(n + 1, 0);
  for (int x = 0; x < n; ++x)
    for (int k = 0; k < hc[x]; ++k) { ++off[x + 1]; ++off[hn[(size_t)x * K + k] + 1]; }
  for (int x = 0; x < n; ++x) off[x + 1] += off[x];
  vector<int> adj(off[n]);
  {
    vector<int> pos(off.begin(), off.end() - 1);
    for (int x = 0; x < n; ++x)
      for (int k = 0; k < hc[x]; ++k) { const int y = hn[(size_t)x * K + k]; adj[pos[x]++] = y; adj[pos[y]++] = x; }
  }
  vector<int>().swap(hn);
  vector<double>().swap(hw);
  // the skeleton relabelled in breadth-first order (the input's labels may be in any order: then every step of a
  // search is a cache miss; in this order a set's vertices and their lists lie together).  lab[new] = old.
  vector<int> lab;
  lab.reserve(n);
  {
    vector<int> nw(n, -1);
    for (int s0 = 0; s0 < n; ++s0) {
      if (nw[s0] >= 0) continue;
      nw[s0] = (int)lab.size();
      lab.push_back(s0);
      for (size_t h = lab.size() - 1; h < lab.size(); ++h) {
        const int x = lab[h];
        for (int t = off[x]; t < off[x + 1]; ++t) {
          const int y = adj[t];
          if (nw[y] < 0) { nw[y] = (int)lab.size(); lab.push_back(y); }
        }
      }
    }
    vector<int> off2(n + 1, 0), adj2(adj.size());
    for (int k = 0; k < n; ++k) off2[k + 1] = off2[k] + off[lab[k] + 1] - off[lab[k]];
    for (int k = 0; k < n; ++k) {
      const int x = lab[k];
      int o = off2[k];
      for (int t = off[x]; t < off[x + 1]; ++t) adj2[o++] = nw[adj[t]];
    }
    off.swap(off2);
    adj.swap(adj2);
  }
  const double tg1 = het_now();
  // recursive halving.  part[x] = id of the set (or component) x is in now; a search stays inside one id.  Two halves
  // share no vertex, so they can run side by side on the shared arrays (ids from one atomic counter; the stamps of a
  // branch only have to differ from those used on its vertices before, so a branch starts from its parent's).
  vector<int> idx(n), part(n, 0), mark(n, -1), d1(n), d2(n), d3(n), side(n, -1);
  for (int i = 0; i < n; ++i) idx[i] = i;
  std::atomic<int> next_part{1};
  std::mutex leaf_mu;
  vector<std::pair<int, int>> leaves;  // (lo, hi) of every cell
  struct Work { vector<int> q, ord, best, base, cntk; int stamp = 0; };
  // breadth-first search from s inside the id, vertices marked with a new stamp, into W.q; hop counts into dist
  auto bfs = [&](Work& W, int s, int id, int* dist) {
    const int st = W.stamp++;
    W.q.clear();
    W.q.push_back(s);
    mark[s] = st;
    dist[s] = 0;
    for (size_t h = 0; h < W.q.size(); ++h) {
      const int x = W.q[h];
      for (int t = off[x]; t < off[x + 1]; ++t) {
        const int y = adj[t];
        if (part[y] == id && mark[y] != st) { mark[y] = st; dist[y] = dist[x] + 1; W.q.push_back(y); }
      }
    }
  };
  // (hint: a vertex of the set known to be at one end, the parent's landmark on this side: saves a search)
  std::function<void(Work&, int, int, int, int, int)> split = [&](Work& W, int lo, int hi, int id, int hint, int par) {
    if (hi - lo <= N) {
      std::lock_guard<std::mutex> lk(leaf_mu);
      leaves.push_back({lo, hi});
      return;
    }
    // the components of the set in the skeleton, one after the other (the hint's first); the cut at the middle falls
    // in one of them (or between two)
    W.ord.clear();
    const int mid = (hi - lo) / 2;
    int cb = -1, cm = 0, cid = -1, cstart = -1;  // the component the cut falls in: start in ord, size, id, first vertex
    for (int k = lo - (hint >= 0 ? 1 : 0); k < hi; ++k) {
      const int s = k < lo ? hint : idx[k];
      if (part[s] != id) continue;  // in a component found already
      bfs(W, s, id, d1.data());
      const int base = (int)W.ord.size(), m = (int)W.q.size(), my = next_part.fetch_add(1);
      for (int x : W.q) { part[x] = my; W.ord.push_back(x); }
      if (base < mid && mid < base + m) { cb = base; cm = m; cid = my; cstart = s; }
    }
    int end_a = -1, end_b = -1;
    if (cb >= 0) {
      // three landmarks of that component: l1 at one end (the hint, or the last vertex of the search above), l2 the
      // farthest from l1, l3 the farthest from both.  A candidate cut for every pair (a, b): the vertices by
      // hops(a, x) - hops(b, x), cut at the middle (a flat cut between a and b; the median of hops(a, x) alone would
      // be a cap around a).  The candidate with the fewest skeleton edges across (counted on a sample of the first
      // half) is taken: in a box the first pair are opposite corners (a diagonal cut), and a pair of neighbouring
      // corners gives the cut across the box.
      int l1 = hint;
      if (cstart == hint) {  // the search above was from the hint: its order and hop counts (d1) are l1's
        W.base.assign(W.ord.begin() + cb, W.ord.begin() + cb + cm);
      } else {
        l1 = W.ord[cb + cm - 1];
        bfs(W, l1, cid, d1.data());
        W.base = W.q;
      }
      const int l2 = W.base.back();
      bfs(W, l2, cid, d2.data());
      int l3 = l1, bestmin = -1;
      for (int x : W.base) { const int mn = std::min(d1[x], d2[x]); if (mn > bestmin) { bestmin = mn; l3 = x; } }
      bfs(W, l3, cid, d3.data());
      const int* dd[3] = {d1.data(), d2.data(), d3.data()};
      const int lm[3] = {l1, l2, l3};
      const int pa[3] = {0, 0, 1}, pb[3] = {1, 2, 2};
      const int cut = mid - cb, step = std::max(1, cut / 8192);
      long long bestc = -1;
      for (int cnd = 0; cnd < 3; ++cnd) {
        const int* A = dd[pa[cnd]];
        const int* B = dd[pb[cnd]];
        int kmin = INT_MAX, kmax = INT_MIN;
        for (int x : W.base) { const int kk = A[x] - B[x]; kmin = std::min(kmin, kk); kmax = std::max(kmax, kk); }
        W.cntk.assign((size_t)(kmax - kmin) + 2, 0);
        for (int x : W.base) ++W.cntk[A[x] - B[x] - kmin + 1];
        for (int t = 0; t <= kmax - kmin; ++t) W.cntk[t + 1] += W.cntk[t];
        W.q.resize(cm);
        for (int x : W.base) W.q[W.cntk[A[x] - B[x] - kmin]++] = x;
        const int sv = W.stamp++;
        for (int t = 0; t < cut; ++t) side[W.q[t]] = sv;
        long long across = 0;
        for (int t = 0; t < cut; t += step) {
          const int x = W.q[t];
          for (int e = off[x]; e < off[x + 1]; ++e) { const int y = adj[e]; across += part[y] == cid && side[y] != sv; }
        }
        if (bestc < 0 || across < bestc) {
          bestc = across;
          W.best = W.q;
          end_a = lm[pa[cnd]];
          end_b = lm[pb[cnd]];
        }
      }
      for (int t = 0; t < cm; ++t) W.ord[cb + t] = W.best[t];
    }
    const int ida = next_part.fetch_add(1), idb = next_part.fetch_add(1);
    for (int k = 0; k < hi - lo; ++k) { idx[lo + k] = W.ord[k]; part[W.ord[k]] = k < mid ? ida : idb; }
    if (par > 1) {  // the first half on another thread
      std::thread th([&, lo, mid, ida, end_a, par] {
        Work W2;
        W2.stamp = W.stamp;
        split(W2, lo, lo + mid, ida, end_a, par / 2);
      });
      split(W, lo + mid, hi, idb, end_b, par - par / 2);
      th.join();
    } else {
      split(W, lo, lo + mid, ida, end_a, 1);
      split(W, lo + mid, hi, idb, end_b, 1);
    }
  };
  {
    Work W0;
    split(W0, 0, n, 0, -1, T);
  }
  std::sort(leaves.begin(), leaves.end());
  const int nc = (int)leaves.size();
  for (int k = 0; k < nc; ++k)
    for (int t = leaves[k].first; t < leaves[k].second; ++t) cell_out[lab[idx[t]]] = k;
  if (glog)
    fprintf(stderr, "het_graph_cells: n %d M %d K %d threads %d: %d cells; skeleton %.3f s (heaps %.3f; %d entries), halving %.3f s\n",
            n, M, K, T, nc, tg1 - tg0, tg05 - tg0, off[n], het_now() - tg1);
  return nc;
}
// v39: compact cells of about N points from the coordinates (for het_trim_cells): halve the set at the median of its
// widest coordinate until a part has at most N points; cells numbered depth first (neighbouring cells get near
// numbers).  Returns the number of cells.
extern "C" int het_points_cells(int n, int d, const double* X, int N, int* cell_out) {
  if (n <= 0) return 0;
  N = std::max(N, 1);
  vector<int> idx(n);
  for (int i = 0; i < n; ++i) idx[i] = i;
  int nc = 0;
  std::function<void(int, int)> split = [&](int lo, int hi) {
    if (hi - lo <= N) {
      for (int k = lo; k < hi; ++k) cell_out[idx[k]] = nc;
      ++nc;
      return;
    }
    int ax = 0;
    double best = -1;
    for (int a = 0; a < d; ++a) {
      double mn = INF, mx = -INF;
      for (int k = lo; k < hi; ++k) { const double x = X[(size_t)idx[k] * d + a]; mn = std::min(mn, x); mx = std::max(mx, x); }
      if (mx - mn > best) { best = mx - mn; ax = a; }
    }
    const int mid = lo + (hi - lo) / 2;
    std::nth_element(idx.begin() + lo, idx.begin() + mid, idx.begin() + hi, [&](int a, int b) {
      const double xa = X[(size_t)a * d + ax], xb = X[(size_t)b * d + ax];
      return xa < xb || (xa == xb && a < b);
    });
    split(lo, mid);
    split(mid, hi);
  };
  split(0, n);
  return nc;
}
// ---- v42: apex hints for the edges of a point cloud.  For an edge ab of length s at scale s, every point within
// about 0.13 s of the middle of ab is joined to every point of the link (the lens of a and b: its rim is 0.87 s from
// the middle), so a point near the middle is the apex of a cone with high probability once the link is large, where
// the endpoints' nearest neighbours (the candidates of v27) lie near an end.  hint[e] = the point nearest the middle of
// edge e among the 2^k cells around it (k = d axes, d = 2 or 3; the cells whose block is centred nearest the middle, so
// that a point within half a cell side of the middle is always found), or -1.  The cell side follows the row point's
// degree (counted on the edges): thr / 4, 6, 9, 13.5 or 20.25, the coarsest whose block holds at most about 6 points;
// a cell keeps its first 4 points (Morton order) in one cache line, and the 8 slots of a pair of cells are compared at
// once (AVX2).  Rows whose degree is below HET_HINT_DEG (200) get no hints: there the nearest neighbours already find
// most apexes and a hint costs about as much as it saves (torus R^3, degree 85: 0.94x trimming, +6% making them); and
// none at all when the dense rows hold under 5% of the edges.  v46 (het_mid_hints2, given the top degree): every row
// got hints when H2 or higher was asked for on 2^21 edges or more.  v47: the rule by its measured cause.  Making a hint
// costs 53-63 ns per edge at every size (2 threads; torus 2x10^4 and 10^5, square 2x10^4, cube R^3 10^5), while what
// it saves in the trimming grows with the row's degree: 14 ns per edge at degree 30, 55 at 86, 64-87 at 102, 148 at
// 144 -- so the break-even is near degree 90, not a size.  Rows of degree 96 or more get hints when H2 or higher is
// asked for (2 threads, 96 against every row: torus 2x10^4 0.96, 10^5 0.94, cube R^3 10^5 at degree 86 0.92, at 144
// 1.00, Gaussian mixture 3x10^5 0.99, blobs 3x10^5 1.00; against 200: 0.95-0.99, at degree 144 0.87); 200 below H2.
static long long het_mid_hints_impl(int n, int d, const double* X, long long M, const int* r, const int* c, double thr,
                                    int threads, int* hint, int maxdim, bool geo = false) {
  if (n < 3 || d < 2 || d > 3 || M <= 0 || !(thr > 0) || !std::isfinite(thr)) {
    for (long long e = 0; e < M; ++e) hint[e] = -1;
    return -1;
  }
  const bool prof = std::getenv("HET_PROF") != nullptr && !t_quiet;
  const double tA = het_now();
  const int k = d;  // axes
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  for (int a = 0; a < k; ++a) { lo[a] = INF; hi[a] = -INF; }
  vector<uint8_t> ok(n, 1);
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < k; ++a) {
      const double x = X[(size_t)i * d + a];
      if (!std::isfinite(x)) { ok[i] = 0; continue; }
      lo[a] = std::min(lo[a], x);
      hi[a] = std::max(hi[a], x);
    }
  for (int a = 0; a < k; ++a) if (!(hi[a] >= lo[a])) return -1;
  // every point's degree (both ends of the edges; threads count their share of the edges).  Rows below hint_deg get
  // no hints (sparse rows: the endpoints' nearest neighbours already find most apexes, and the hints would cost about as
  // much as they save; HET_HINT_DEG)
  double hint_deg = maxdim >= 2 ? 96 : 200;  // (v47: rows of degree 96 or more for H2 and up, at any size)
  if (geo) hint_deg = 0;  // (v48: every row: a geometric apex saves the whole static part at any degree)
  if (const char* hd = std::getenv(geo ? "HET_GEO_DEG" : "HET_HINT_DEG")) hint_deg = std::atof(hd);
  int T = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency());
  T = std::max(1, std::min(T, 64));
  if (M < 200000) T = 1;
  // one pass over the edges (threads take equal shares): whether they are grouped by their first end (as
  // het_points_fill writes them), every point's count as a first end (its row's length) and as a second end
  vector<int> rlen(n, 0), deg(n, 0);
  bool grouped = true;
  {
    vector<vector<int>> part(T > 1 ? 2 * (T - 1) : 0, vector<int>(n, 0));
    vector<uint8_t> grp(T, 1);
    auto cnt = [&](int tid) {
      int* rl = tid ? part[2 * (tid - 1)].data() : rlen.data();
      int* cl = tid ? part[2 * (tid - 1) + 1].data() : deg.data();
      const long long e0 = M * tid / T, e1 = M * (tid + 1) / T;
      bool g = true;
      int prev = e0 > 0 ? r[e0 - 1] : -1;
      for (long long e = e0; e < e1; ++e) {
        const int a = r[e], b = c[e];
        g = g && a >= prev && a >= 0 && a < n;
        prev = a;
        if (a >= 0 && a < n) ++rl[a];
        if (b >= 0 && b < n) ++cl[b];
      }
      grp[tid] = g;
    };
    vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(cnt, t);
    cnt(0);
    for (auto& t : th) t.join();
    for (int t = 1; t < T; ++t)
      for (int i = 0; i < n; ++i) { rlen[i] += part[2 * (t - 1)][i]; deg[i] += part[2 * (t - 1) + 1][i]; }
    for (int t = 0; t < T; ++t) grouped = grouped && grp[t];
    for (int i = 0; i < n; ++i) deg[i] += rlen[i];
  }
  {  // dense rows holding under 5% of the edges (or none): no hints at all, and no grids (a few dense points, as on a
     // torus's inner rim, would only make the trimming carry hints for nothing)
    long long dense_edges = 0;
    for (int i = 0; i < n; ++i) if (ok[i] && deg[i] >= hint_deg) dense_edges += rlen[i];
    if (dense_edges == 0 || (!geo && (double)dense_edges < 0.05 * (double)M)) {
      for (long long e = 0; e < M; ++e) hint[e] = -1;
      return 0;
    }
  }
  vector<long long> roff;
  if (grouped) {
    roff.assign((size_t)n + 1, 0);
    for (int i = 0; i < n; ++i) roff[i + 1] = roff[i] + rlen[i];
  }
  const double tB = het_now();
  // three cell sides, thr / 4, 6, 9; a row (its point's degree) takes the coarsest whose 2^k cells around a middle hold
  // at most about 6 points on average (degree x (2 side / thr)^k / the unit ball's volume)
  const int NL = 5;
  const double DIV[NL] = {4.0, 6.0, 9.0, 13.5, 20.25};
  const double vk = k == 3 ? 4.18879 : 3.14159;
  auto level_of = [&](double deg) -> int {
    for (int L = 0; L < NL; ++L)
      if (deg * std::pow(2.0 / DIV[L], k) / vk <= 6.0) return L;
    return NL - 1;
  };
  vector<uint8_t> lev(n, 255);  // 255: no hints
  bool used[NL] = {true, false, false, false, false};
  for (int i = 0; i < n; ++i)
    if (ok[i] && deg[i] >= hint_deg) { lev[i] = (uint8_t)level_of((double)deg[i]); used[lev[i]] = true; }
  auto spread = [](uint64_t x) -> uint64_t {  // 21 bits -> every third bit (Morton order)
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2) & 0x1249249249249249ULL;
    return x;
  };
  auto pack = [](long long q0, long long q1, long long q2) -> uint64_t {
    return (uint64_t)q0 | (uint64_t)q1 << 21 | (uint64_t)q2 << 42;
  };
  auto hmix = [](uint64_t x) -> uint64_t { x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; return x; };
  const uint64_t EMPTY = ~uint64_t(0);
  const long long QM = (1 << 21) - 64;
  // a level: its cells (occupied ones), each with CAP slots (coordinates relative to lo as float, label; empty slots:
  // +inf and -1), and a hash table from the packed cell coordinates to the cell
  const int CAP = 4;
  struct alignas(64) Cell { float x[4], y[4], z[4]; int id[4]; };  // CAP = 4 slots: one cache line
  struct Level {
    double h = 0, ih = 0;
    int HW = 0, BW = 0;
    size_t H = 0;
    vector<uint64_t> hkey;
    vector<int> hcell;
    vector<Cell> cl;  // the occupied cells, then one empty cell (for absent ones)
  };
  Level lv[NL];
  vector<int> morton_rows;  // the rows in the Morton order of the first level
  const float FINF = std::numeric_limits<float>::infinity();
  // v44: the levels are made side by side (a level to a thread when there are threads; the same cells), in two passes
  // around this thread's allocation of their arrays: the threads only fill room reserved here.  (Memory a thread
  // allocates goes back to its own malloc arena when freed, out of reach of the trimming that follows: with the arrays
  // allocated on the threads, the 3x10^5 mixture's trimming peak was 36 MB higher.)
  vector<int> ulev;
  for (int L = 0; L < NL; ++L) if (used[L]) ulev.push_back(L);
  struct KP { uint64_t mort, key; int i; };
  vector<vector<KP>> kps(NL);
  for (int L : ulev) kps[L].reserve(n);
  int ncells[NL] = {0, 0, 0, 0, 0};
  auto sort_level = [&](int L) {  // (on a thread: kps[L] has its room) the points by cell in Morton order, the cells
    Level& G = lv[L];
    G.h = thr / DIV[L];
    for (int a = 0; a < k; ++a) while ((hi[a] - lo[a]) / G.h > (double)QM) G.h *= 2;
    G.ih = 1.0 / G.h;
    G.HW = (int)std::ceil(thr * G.ih / 2) + 1;
    G.BW = 2 * G.HW + 1;
    vector<KP>& kp = kps[L];
    for (int i = 0; i < n; ++i) {
      if (!ok[i]) continue;
      long long q[3] = {0, 0, 0};
      for (int a = 0; a < k; ++a) q[a] = (long long)std::floor((X[(size_t)i * d + a] - lo[a]) * G.ih);
      kp.push_back({spread((uint64_t)q[0]) | spread((uint64_t)q[1]) << 1 | spread((uint64_t)q[2]) << 2, pack(q[0], q[1], q[2]), i});
    }
    std::sort(kp.begin(), kp.end(), [](const KP& x, const KP& y) { return x.mort < y.mort || (x.mort == y.mort && x.i < y.i); });
    int ncell = 0;
    for (size_t t = 0; t < kp.size(); ++t) ncell += !t || kp[t].key != kp[t - 1].key;
    ncells[L] = ncell;
    G.H = 1;
    while (G.H < 2 * (size_t)ncell + 2) G.H <<= 1;
  };
  auto make_level = [&](int L) {  // (on a thread: the arrays have their room) the cells and the hash table
    Level& G = lv[L];
    vector<KP>& kp = kps[L];
    if (L == 0)  // (level 0 is always made: the order of the first level)
      for (const KP& t : kp) morton_rows.push_back(t.i);
    const int ncell = ncells[L];
    {
      Cell e0;
      for (int s2 = 0; s2 < CAP; ++s2) { e0.x[s2] = e0.y[s2] = e0.z[s2] = FINF; e0.id[s2] = -1; }
      G.cl.assign((size_t)ncell + 1, e0);  // (+1: the empty cell, for absent ones)
    }
    G.hkey.assign(G.H, EMPTY);
    G.hcell.assign(G.H, -1);
    int ci = -1, fill = 0;
    for (size_t t = 0; t < kp.size(); ++t) {
      if (!t || kp[t].key != kp[t - 1].key) {
        ++ci;
        fill = 0;
        size_t sl = hmix(kp[t].key) & (G.H - 1);
        while (G.hkey[sl] != EMPTY) sl = (sl + 1) & (G.H - 1);
        G.hkey[sl] = kp[t].key;
        G.hcell[sl] = ci;
      }
      if (fill < CAP) {  // (more than CAP points in a cell: the first CAP in Morton order)
        Cell& C = G.cl[(size_t)ci];
        const int i = kp[t].i;
        C.x[fill] = (float)(X[(size_t)i * d + 0] - lo[0]);
        C.y[fill] = (float)(X[(size_t)i * d + 1] - lo[1]);
        C.z[fill] = k > 2 ? (float)(X[(size_t)i * d + 2] - lo[2]) : 0.0f;
        C.id[fill] = i;
        ++fill;
      }
    }
    vector<KP>().swap(kp);
  };
  {
    const int TL = std::min<int>(T, (int)ulev.size());
    het_par(TL, [&](int t) { for (size_t q = t; q < ulev.size(); q += TL) sort_level(ulev[q]); });
    for (int L : ulev) {  // (this thread: the levels' arrays)
      lv[L].cl.reserve((size_t)ncells[L] + 1);
      lv[L].hkey.reserve(lv[L].H);
      lv[L].hcell.reserve(lv[L].H);
    }
    morton_rows.reserve(n);
    het_par(TL, [&](int t) { for (size_t q = t; q < ulev.size(); q += TL) make_level(ulev[q]); });
  }
  const double tC = het_now();
  std::atomic<long long> made{0}, next_blk{0}, made_geo{0};
  auto work = [&](int tid) {
    // per level: a window cache of its cells (slot = the low 4 bits of every coordinate: a 16^k window; the rows go in
    // Morton order, so the window moves slowly); an absent cell is the empty cell ncell (all slots empty)
    // (8-byte entries: a 32-bit tag of the cell's key and the cell; a wrong match, about 2^-32 per lookup, would only
    // give a poorer hint)
    struct CE { uint32_t tag; int cell; };
    vector<CE> wc[NL];
    int wb[NL];  // window bits per coordinate: 4 (16 cells), 5 for the two finest sides (a row spans up to 23 cells)
    for (int L = 0; L < NL; ++L) {
      wb[L] = L >= 3 ? 5 : 4;
      if (used[L]) wc[L].assign((size_t)1 << (wb[L] * k), CE{0, -1});
    }
    auto find = [&](int L, long long q0, long long q1, long long q2) -> int {
      const Level& G = lv[L];
      const int none = (int)G.cl.size() - 1;
      if (q0 < 0 || q1 < 0 || q2 < 0) return none;
      const uint64_t key = pack(q0, q1, q2);
      const uint64_t hk = hmix(key);
      const uint32_t tag = (uint32_t)(hk >> 32) | 1u;
      const int B_ = wb[L];
      const long long msk = (1LL << B_) - 1;
      CE& ce = wc[L][(size_t)((q0 & msk) | (q1 & msk) << B_ | (q2 & msk) << (2 * B_))];
      if (ce.tag == tag) return ce.cell;
      size_t sl = hk & (G.H - 1);
      int res = none;
      while (G.hkey[sl] != EMPTY) {
        if (G.hkey[sl] == key) { res = G.hcell[sl]; break; }
        sl = (sl + 1) & (G.H - 1);
      }
      ce.tag = tag;
      ce.cell = res;
      return res;
    };
    long long mine = 0, mine_geo = 0;
    // v48: the geometric test in double, relative to a (every error is then relative to s = |ab|): z inside the spindle
    // of ab, (rho + R)^2 + t^2 < s^2 with R the lens's rim radius (see het_geo_hints), with a relative margin of 1e-9
    // (the stored values and these sums agree to about 1e-15 relative)
    auto geo_ok = [&](int a, int b, int z) -> bool {
      const double *A = X + (size_t)a * d, *Bp = X + (size_t)b * d, *Z = X + (size_t)z * d;
      double ab[3] = {0, 0, 0}, zm[3] = {0, 0, 0}, s2 = 0;
      for (int t = 0; t < k; ++t) { ab[t] = Bp[t] - A[t]; s2 += ab[t] * ab[t]; }
      const double sl = std::sqrt(s2);
      if (!(sl > 0) || !std::isfinite(sl)) return false;
      double tt = 0;
      for (int t = 0; t < k; ++t) { zm[t] = (Z[t] - A[t]) - 0.5 * ab[t]; tt += zm[t] * ab[t]; }
      tt /= sl;
      double rho2 = 0;
      for (int t = 0; t < k; ++t) { const double q = zm[t] - tt * (ab[t] / sl); rho2 += q * q; }  // (the normal part)
      const double rho = std::sqrt(rho2);
      const double s_lo = sl * (1 - 1e-9), s_hi = sl * (1 + 1e-9);
      const double R1 = std::sqrt(s_hi * s_hi - 0.25 * s2);
      const double f = (rho + R1) * (rho + R1) + tt * tt;
      return std::isfinite(f) && f < s_lo * s_lo;
    };
    auto one = [&](long long e, int L) {
      const int a = r[e], b = c[e];
      if (b < 0 || b >= n || !ok[b]) { hint[e] = -1; return; }
      if (geo) {  // v48: the candidate of largest spindle margin (float), verified in double
        const Level& G = lv[L];
        float m[3] = {0, 0, 0}, uv[3] = {0, 0, 0};
        long long base[3] = {0, 0, 0};
        double sq = 0;
        for (int t = 0; t < k; ++t) { const double q = X[(size_t)b * d + t] - X[(size_t)a * d + t]; sq += q * q; }
        const double sd = std::sqrt(sq);
        if (!(sd > 0)) { hint[e] = -1; return; }
        for (int t = 0; t < k; ++t) {
          const double mm = (X[(size_t)a * d + t] + X[(size_t)b * d + t]) * 0.5 - lo[t];
          m[t] = (float)mm;
          uv[t] = (float)((X[(size_t)b * d + t] - X[(size_t)a * d + t]) / sd);
          base[t] = (long long)std::floor(mm * G.ih - 0.5);
        }
        const float sf = (float)sd, s2f = sf * sf, r3f = 0.8660254f * sf;
        const int runs = k > 2 ? 4 : 2;
        const float NINF = -FINF;
        float bm = NINF;
        int best = -1;
#ifdef __AVX2__
        const __m256 mx = _mm256_set1_ps(m[0]), my = _mm256_set1_ps(m[1]), mz = _mm256_set1_ps(m[2]);
        const __m256 ux = _mm256_set1_ps(uv[0]), uy = _mm256_set1_ps(uv[1]), uz = _mm256_set1_ps(uv[2]);
        const __m256 vs2 = _mm256_set1_ps(s2f), vr3 = _mm256_set1_ps(r3f), vzero = _mm256_setzero_ps();
        const __m256 vninf = _mm256_set1_ps(NINF);
        const __m256i va = _mm256_set1_epi32(a), vb = _mm256_set1_epi32(b), vneg = _mm256_set1_epi32(-1);
        __m256 vbm = vninf;
        __m256i vbi = _mm256_set1_epi32(INT_MAX);
        for (int z = 0; z < runs; ++z) {
          const long long q1 = base[1] + (z & 1), q2 = k > 2 ? base[2] + (z >> 1) : 0;
          const Cell& C0 = G.cl[(size_t)find(L, base[0], q1, q2)];
          const Cell& C1 = G.cl[(size_t)find(L, base[0] + 1, q1, q2)];
          const __m256i I8 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i*)C0.id)),
                                                     _mm_load_si128((const __m128i*)C1.id), 1);
          const __m256i bad = _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(I8, va), _mm256_cmpeq_epi32(I8, vb)),
                                              _mm256_cmpeq_epi32(I8, vneg));
          if (_mm256_testc_si256(bad, _mm256_set1_epi32(-1))) continue;  // (no usable slot)
          const __m256 X8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.x)), _mm_load_ps(C1.x), 1);
          const __m256 Y8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.y)), _mm_load_ps(C1.y), 1);
          const __m256 Z8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.z)), _mm_load_ps(C1.z), 1);
          const __m256 dx = _mm256_sub_ps(X8, mx), dy = _mm256_sub_ps(Y8, my), dz = _mm256_sub_ps(Z8, mz);
          const __m256 tt = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, ux), _mm256_mul_ps(dy, uy)), _mm256_mul_ps(dz, uz));
          const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
          const __m256 t2 = _mm256_mul_ps(tt, tt);
          const __m256 rho = _mm256_sqrt_ps(_mm256_max_ps(_mm256_sub_ps(d2, t2), vzero));
          const __m256 lim2 = _mm256_sub_ps(vs2, t2);
          __m256 mg = _mm256_sub_ps(_mm256_sub_ps(_mm256_sqrt_ps(_mm256_max_ps(lim2, vzero)), vr3), rho);
          const __m256 inval = _mm256_or_ps(_mm256_castsi256_ps(bad), _mm256_cmp_ps(lim2, vzero, _CMP_LE_OQ));
          mg = _mm256_blendv_ps(mg, vninf, inval);
          mg = _mm256_blendv_ps(mg, vninf, _mm256_cmp_ps(mg, mg, _CMP_UNORD_Q));  // (nan: an empty slot's infinities)
          const __m256 gt = _mm256_cmp_ps(mg, vbm, _CMP_GT_OQ);
          const __m256 eq = _mm256_and_ps(_mm256_cmp_ps(mg, vbm, _CMP_EQ_OQ), _mm256_cmp_ps(mg, vninf, _CMP_GT_OQ));
          const __m256 better = _mm256_or_ps(gt, _mm256_and_ps(eq, _mm256_castsi256_ps(_mm256_cmpgt_epi32(vbi, I8))));
          vbm = _mm256_blendv_ps(vbm, mg, better);
          vbi = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(vbi), _mm256_castsi256_ps(I8), better));
        }
        alignas(32) float fm[8];
        alignas(32) int fi[8];
        _mm256_store_ps(fm, vbm);
        _mm256_store_si256((__m256i*)fi, vbi);
        for (int s3 = 0; s3 < 8; ++s3)
          if (fm[s3] > bm || (fm[s3] == bm && fm[s3] > NINF && fi[s3] < best)) { bm = fm[s3]; best = fi[s3]; }
#else
        for (int z = 0; z < runs; ++z) {
          const long long q1 = base[1] + (z & 1), q2 = k > 2 ? base[2] + (z >> 1) : 0;
          for (int half = 0; half < 2; ++half) {
            const Cell& C0 = G.cl[(size_t)find(L, base[0] + half, q1, q2)];
            for (int s3 = 0; s3 < CAP; ++s3) {
              const int y = C0.id[s3];
              if (y < 0 || y == a || y == b) continue;
              const float dx = C0.x[s3] - m[0], dy = C0.y[s3] - m[1], dz = C0.z[s3] - m[2];
              const float tt = dx * uv[0] + dy * uv[1] + dz * uv[2];
              const float lim2 = s2f - tt * tt;
              if (!(lim2 > 0)) continue;
              const float mg = std::sqrt(lim2) - r3f - std::sqrt(std::max(dx * dx + dy * dy + dz * dz - tt * tt, 0.0f));
              if (mg > bm || (mg == bm && y < best)) { bm = mg; best = y; }
            }
          }
        }
#endif
        if (best < 0) { hint[e] = -1; return; }
        // (float coordinates relative to lo: a candidate within 1% of s outside is checked too)
        const bool g = bm > -0.01f * sf && geo_ok(a, b, best);
        hint[e] = g ? (best | HET_GEO) : best;
        ++mine;
        mine_geo += g;
        return;
      }
      const Level& G = lv[L];
      float m[3] = {0, 0, 0};
      long long base[3] = {0, 0, 0};
      for (int t = 0; t < k; ++t) {
        const double mm = (X[(size_t)a * d + t] + X[(size_t)b * d + t]) * 0.5 - lo[t];
        m[t] = (float)mm;
        base[t] = (long long)std::floor(mm * G.ih - 0.5);
      }
      const int runs = k > 2 ? 4 : 2;
      float bd = FINF;
      int best = -1;
#ifdef __AVX2__
      const __m256 mx = _mm256_set1_ps(m[0]), my = _mm256_set1_ps(m[1]), mz = _mm256_set1_ps(m[2]);
      const __m256 vinf = _mm256_set1_ps(FINF);
      const __m256i va = _mm256_set1_epi32(a), vb = _mm256_set1_epi32(b);
      __m256 vbd = vinf;
      __m256i vbi = _mm256_set1_epi32(INT_MAX);
      for (int z = 0; z < runs; ++z) {
        const long long q1 = base[1] + (z & 1), q2 = k > 2 ? base[2] + (z >> 1) : 0;
        const Cell& C0 = G.cl[(size_t)find(L, base[0], q1, q2)];
        const Cell& C1 = G.cl[(size_t)find(L, base[0] + 1, q1, q2)];
        const __m256 X8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.x)), _mm_load_ps(C1.x), 1);
        const __m256 Y8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.y)), _mm_load_ps(C1.y), 1);
        const __m256 Z8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(C0.z)), _mm_load_ps(C1.z), 1);
        const __m256i I8 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i*)C0.id)),
                                                   _mm_load_si128((const __m128i*)C1.id), 1);
        const __m256 dx = _mm256_sub_ps(X8, mx), dy = _mm256_sub_ps(Y8, my), dz = _mm256_sub_ps(Z8, mz);
        __m256 dd = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
        const __m256i ex = _mm256_or_si256(_mm256_cmpeq_epi32(I8, va), _mm256_cmpeq_epi32(I8, vb));
        dd = _mm256_blendv_ps(dd, vinf, _mm256_castsi256_ps(ex));
        const __m256 lt = _mm256_cmp_ps(dd, vbd, _CMP_LT_OQ);
        const __m256 eq = _mm256_and_ps(_mm256_cmp_ps(dd, vbd, _CMP_EQ_OQ), _mm256_cmp_ps(dd, vinf, _CMP_LT_OQ));
        const __m256 better = _mm256_or_ps(lt, _mm256_and_ps(eq, _mm256_castsi256_ps(_mm256_cmpgt_epi32(vbi, I8))));
        vbd = _mm256_blendv_ps(vbd, dd, better);
        vbi = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(vbi), _mm256_castsi256_ps(I8), better));
      }
      alignas(32) float fd[8];
      alignas(32) int fi[8];
      _mm256_store_ps(fd, vbd);
      _mm256_store_si256((__m256i*)fi, vbi);
      for (int s2 = 0; s2 < 8; ++s2)
        if (fd[s2] < bd || (fd[s2] == bd && fd[s2] < FINF && fi[s2] < best)) { bd = fd[s2]; best = fi[s2]; }
#else
      for (int z = 0; z < runs; ++z) {
        const long long q1 = base[1] + (z & 1), q2 = k > 2 ? base[2] + (z >> 1) : 0;
        for (int half = 0; half < 2; ++half) {
          const Cell& C0 = G.cl[(size_t)find(L, base[0] + half, q1, q2)];
          for (int s2 = 0; s2 < CAP; ++s2) {
            const int y = C0.id[s2];
            if (y < 0 || y == a || y == b) continue;
            const float d0 = C0.x[s2] - m[0], d1 = C0.y[s2] - m[1], d2 = C0.z[s2] - m[2];
            const float dd = d0 * d0 + d1 * d1 + d2 * d2;
            if (dd < bd || (dd == bd && y < best)) { bd = dd; best = y; }
          }
        }
      }
#endif
      hint[e] = bd < FINF ? best : -1;
      mine += bd < FINF;
    };
    if (grouped) {  // blocks of the Morton order, taken in turn (the dense rows cost the most)
      const long long np = (long long)morton_rows.size();
      // A single dense row can have thousands of edges. Even a whole cloud
      // smaller than the old 2048-row block may need millions of hint lookups.
      const long long BLK = M >= 96 * np ? std::clamp(np / (8 * T), 16LL, 2048LL) : 2048;
      for (;;) {
        const long long t0 = next_blk.fetch_add(1) * BLK;
        if (t0 >= np) break;
        const long long t1 = std::min(np, t0 + BLK);
        for (long long t = t0; t < t1; ++t) {
          const int i = morton_rows[t];
          const int L = lev[i];
          if (L == 255) { for (long long e = roff[i]; e < roff[i + 1]; ++e) hint[e] = -1; continue; }
          for (long long e = roff[i]; e < roff[i + 1]; ++e) one(e, L);
        }
      }
      if (tid == 0)  // the rows of points without a cell (non-finite coordinates), and edges outside the rows
        for (int i = 0; i < n; ++i) if (!ok[i]) for (long long e = roff[i]; e < roff[i + 1]; ++e) hint[e] = -1;
    } else {
      const long long e0 = M * tid / T, e1 = M * (tid + 1) / T;
      for (long long e = e0; e < e1; ++e) {
        hint[e] = -1;
        const int i = r[e];
        if (i >= 0 && i < n && ok[i] && lev[i] != 255) one(e, lev[i]);
      }
    }
    made += mine;
    made_geo += mine_geo;
  };
  vector<std::thread> th;
  for (int t = 1; t < T; ++t) th.emplace_back(work, t);
  work(0);
  for (auto& t : th) t.join();
  if (prof)
    fprintf(stderr, "het_mid_hints: n %d M %lld threads %d | rows %.3f levels (%d%d%d%d%d) %.3f hints %.3f s | %lld hints%s %lld\n",
            n, M, T, tB - tA, (int)used[0], (int)used[1], (int)used[2], (int)used[3], (int)used[4], tC - tB, het_now() - tC,
            made.load(), geo ? ", geometric (v48)" : "", made_geo.load());
  return made.load();
}
extern "C" long long het_mid_hints(int n, int d, const double* X, long long M, const int* r, const int* c, double thr,
                                   int threads, int* hint) {
  return het_mid_hints_impl(n, d, X, M, r, c, thr, threads, hint, -1);
}
// v46: as het_mid_hints, given the top degree of the homology asked for (maxdim): it decides which rows get hints
// v48: geometric apexes.  For an edge ab of value s, its link at time s lies in the lens of a and b (radius s), which
// lies within (sqrt 3 / 2) s of the middle; a point z with (rho + R)^2 + t^2 < s^2 (t along ab from the middle, rho
// across, R = (sqrt 3 / 2) s the lens's rim radius) is closer than s to every point of the lens (the farthest point of
// the lens from such a z is on the rim: on each of the two spherical caps the farthest point lies outside the cap).
// So every member of the link is joined to z by an edge shorter than s, still present when ab is certified (longest
// first), and so are za and zb: the link at time s is a cone on z, with no row read.  hint[e] = z | HET_GEO when the
// candidate of largest margin among the cells around the middle (as het_mid_hints, every row) passes that test in double
// (relative margin 1e-9), else that candidate alone (a hint) or -1.  Valid only for the edges of X at a threshold (every
// pair within it, hetpy.edges_points), as the trimming assumes for the bit.  Returns the number of hints.
extern "C" long long het_geo_hints(int n, int d, const double* X, long long M, const int* r, const int* c, double thr,
                                   int threads, int* hint, int maxdim) {
  return het_mid_hints_impl(n, d, X, M, r, c, thr, threads, hint, maxdim, true);
}
extern "C" long long het_mid_hints2(int n, int d, const double* X, long long M, const int* r, const int* c, double thr,
                                    int threads, int* hint, int maxdim) {
  return het_mid_hints_impl(n, d, X, M, r, c, thr, threads, hint, maxdim);
}

// v48: the cells' trimming of a point cloud whose edge list is never made.  het_trim_cells_impl's decisions word for
// word, with every pass over the edge list made from the coordinates instead (SortedPoints: a grid of side thr, the
// points in its Morton order, so X must already be in that order -- hetpy.edges_points_sorted gives it): one
// enumeration of the pairs for the edges' count, the degrees, the edges between cells and the boundary vertices; the
// boundary vertices' other cells and the flood's matrix from the pairs of boundary vertices; and every subproblem from
// the pairs at its cell's points and among its vertices -- read in the order het_trim_cells_impl reads them from the
// edge list, so a subproblem is the same (the same vertices, edges, values, fixed edges and order).  An edge owned by a
// cell done is present iff that cell kept it (its kept list, read only after it is done; the alive array of M bytes
// is gone), and the hints come from each subproblem's own points (het_mid_hints_impl on them: the global rows' rule
// on a subproblem's rows; the decisions then differ a little from the edge list's way with global hints, never without
// hints).  Nothing of size M exists but a subproblem's arrays; the kept edges come out in the edge list's order.  The
// fallbacks to the one pass list the edges then (the spatial generator) with hints as hetph makes them.
static long long het_trim_points_cells_impl(int n, int d, const double* X, double thr, int qmask, const int* limits,
                                           int threads, long long* stats_out, const int* cell_in, int ncells,
                                           double max_halo, double merge_r, long long* info_out, int hint_maxdim,
                                           vector<int>& out_r, vector<int>& out_c, vector<double>& out_v) {
  const bool hprof = std::getenv("HET_PROF") != nullptr;
  long long info[14] = {0};
  auto out_info = [&]() { if (info_out) for (int k = 0; k < 14; ++k) info_out[k] = info[k]; };
  out_r.clear(); out_c.clear(); out_v.clear();
  // the points' grid (side thr, Morton order): X must be in its order already (hetpy.edges_points_sorted's)
  SortedPoints G;
  G.want_full = true;
  if (!G.build(n, d, X, thr, threads)) return -1;
  for (int p = 0; p < n; ++p) if (G.perm[p] != p) return -2;
  const bool hints_on = hint_maxdim >= 0 && (d == 2 || d == 3);
  // every edge listed (by the spatial generator) and the one pass, hints as hetph makes them
  long long M = 0;
  auto one_pass = [&]() -> long long {
    out_info();
    vector<long long> off((size_t)n + 1, 0);
    G.for_threads([&](int t) {
      for (int c = G.rb[t]; c < G.rb[t + 1]; ++c)
        for (int p = G.start[c]; p < G.start[c + 1]; ++p) {
          long long m = 0;
          G.row(c, p, [&](int, double) { ++m; });
          off[(size_t)p + 1] = m;
        }
    });
    for (int p = 0; p < n; ++p) off[(size_t)p + 1] += off[p];
    const long long MM = off[n];
    if (MM > INT_MAX) return -3;
    vector<int> r(MM), c(MM);
    vector<double> v(MM);
    G.for_threads([&](int t) {
      for (int cc = G.rb[t]; cc < G.rb[t + 1]; ++cc)
        for (int p = G.start[cc]; p < G.start[cc + 1]; ++p) {
          long long k = off[p];
          G.row(cc, p, [&](int q, double val) { r[k] = p; c[k] = q; v[k] = val; ++k; });
        }
    });
    vector<long long>().swap(off);
    vector<int> hh;
    const int* hp = nullptr;
    if (hints_on && MM > 0) {
      hh.resize(MM);
      if (het_mid_hints_impl(n, d, X, MM, r.data(), c.data(), thr, threads, hh.data(), hint_maxdim) > 0) hp = hh.data();
      else vector<int>().swap(hh);
    }
    vector<uint8_t> kp(MM, 1);
    het_trim_impl(n, (int)MM, r.data(), c.data(), v.data(), qmask, limits, threads, kp.data(), stats_out, nullptr, hp);
    long long K = 0;
    for (long long e = 0; e < MM; ++e) K += kp[e];
    out_r.reserve(K); out_c.reserve(K); out_v.reserve(K);
    for (long long e = 0; e < MM; ++e)
      if (kp[e]) { out_r.push_back(r[e]); out_c.push_back(c[e]); out_v.push_back(v[e]); }
    return K;
  };
  if (!cell_in || ncells < 2 || n < 2) return one_pass();
  for (int x = 0; x < n; ++x)
    if (cell_in[x] < 0 || cell_in[x] >= ncells) return one_pass();
  if (ncells > 4096) return one_pass();  // (the cell matrices below; callers use larger cells)
  const double t_all = het_now();
  info[12] = ncells;
  vector<uint8_t> bnd(n, 0);  // v45: vertices with a neighbour in another (given) cell
  // one enumeration of the pairs (threads over cell ranges, their counts summed): the edges, every vertex's degree,
  // the edges between two given cells (and those cells' matrix), the boundary vertices
  vector<int> deg(n, 0);
  vector<long long> cnt0((size_t)ncells * ncells, 0);
  long long cross = 0;
  {
    const int TT = G.T;
    vector<vector<int>> degt(TT - 1, vector<int>(n, 0));
    vector<vector<uint8_t>> bndt(TT - 1, vector<uint8_t>(n, 0));
    vector<vector<long long>> cntt(TT - 1, vector<long long>((size_t)ncells * ncells, 0));
    vector<long long> Mt(TT, 0), crt(TT, 0);
    G.for_threads([&](int t) {
      int* dg = t ? degt[t - 1].data() : deg.data();
      uint8_t* bd = t ? bndt[t - 1].data() : bnd.data();
      long long* ct = t ? cntt[t - 1].data() : cnt0.data();
      long long m = 0, cr = 0;
      for (int c = G.rb[t]; c < G.rb[t + 1]; ++c)
        for (int p = G.start[c]; p < G.start[c + 1]; ++p) {
          const int cp = cell_in[p];
          G.row(c, p, [&](int q, double) {
            ++m; ++dg[p]; ++dg[q];
            const int cq = cell_in[q];
            if (cp != cq) { ++cr; bd[p] = bd[q] = 1; ++ct[(size_t)cp * ncells + cq]; ++ct[(size_t)cq * ncells + cp]; }
          });
        }
      Mt[t] = m; crt[t] = cr;
    });
    for (int t = 0; t < TT; ++t) { M += Mt[t]; cross += crt[t]; }
    for (int t = 1; t < TT; ++t) {
      for (int x = 0; x < n; ++x) { deg[x] += degt[t - 1][x]; bnd[x] |= bndt[t - 1][x]; }
      for (size_t q = 0; q < cnt0.size(); ++q) cnt0[q] += cntt[t - 1][q];
    }
  }
  if (M < 1 || M > INT_MAX) return one_pass();
  {  // a first look, before anything is built: the share of edges between two cells (the estimate below is about
     // 1 + 5.5 x that share on the v39 inputs); above 0.35 the cells cannot pay off
    if (cross > (max_halo - 1.0) / 4.6 * (double)M) {  // (0.35 at max_halo 2.6)
      info[7] = -(long long)std::llround(1000.0 * cross / M);
      if (hprof)
        fprintf(stderr, "het_trim: cells: %.0f%% of the edges between two cells: the one pass\n", 100.0 * cross / M);
      return one_pass();
    }
  }
  // v39: cells too small for their density are merged.  The certificates near a cell's border read the edges of the
  // cells not yet done, all still there (fixed); in a dense region (many neighbours per point) that floods every link
  // with late joiners (v39 experiments: one cell of a Gaussian mixture 18x slower than with nothing fixed).  A cell
  // with fewer than merge_r x (its mean degree) points (narrow against the threshold) joins the adjacent cell it shares
  // the most edges with, until none is left (the densest first).
  // (degrees and the edges between cells by one pass over the edges: nothing of size M is built before the decisions)
  vector<int> cell(cell_in, cell_in + n);
  vector<double> cdeg(ncells, 0.0), cpts(ncells, 0.0);
  for (int x = 0; x < n; ++x) cdeg[cell[x]] += deg[x];
  for (int x = 0; x < n; ++x) cpts[cell[x]] += 1;
  vector<double> cn;  // v45: edges between two cells after merging (ncells x ncells; for the flood merging below)
  if (merge_r > 0) {
    vector<long long> cnt;  // edges between two cells (counted above)
    cnt.swap(cnt0);
    vector<int> to(ncells);
    for (int i = 0; i < ncells; ++i) to[i] = i;
    vector<char> live(ncells, 1);
    for (;;) {
      int i = -1;
      double worst = merge_r;
      // (v42 fix: a cell left without a neighbour (live 2) stays a cell but is not picked again; v39-v41 picked it
      // forever when its ratio stayed below merge_r: e.g. everything merged into one cell of fewer than merge_r x its
      // degree points, or an isolated small dense cluster)
      for (int k = 0; k < ncells; ++k)
        if (live[k] == 1 && cpts[k] > 0) {
          const double ratio = cpts[k] / std::max(cdeg[k] / cpts[k], 1e-9);
          if (ratio < worst) { worst = ratio; i = k; }
        }
      if (i < 0) break;
      int j = -1;
      long long best = 0;
      for (int k = 0; k < ncells; ++k)
        if (live[k] && k != i && cnt[(size_t)i * ncells + k] > best) { best = cnt[(size_t)i * ncells + k]; j = k; }
      if (j < 0) { live[i] = 2; continue; }  // (no neighbour: stays as it is)
      cpts[j] += cpts[i]; cdeg[j] += cdeg[i];
      cpts[i] = cdeg[i] = 0;
      live[i] = 0;
      to[i] = j;
      for (int k = 0; k < ncells; ++k) {
        const long long c2 = cnt[(size_t)i * ncells + k];
        if (!c2 || k == j) continue;
        cnt[(size_t)j * ncells + k] += c2; cnt[(size_t)k * ncells + j] += c2;
        cnt[(size_t)i * ncells + k] = cnt[(size_t)k * ncells + i] = 0;
      }
      cnt[(size_t)i * ncells + j] = cnt[(size_t)j * ncells + i] = 0;
    }
    // relabel: the surviving cells in their order
    vector<int> nid(ncells, -1);
    int nn = 0;
    for (int k = 0; k < ncells; ++k) if (live[k]) nid[k] = nn++;
    auto root = [&](int k) { while (to[k] != k) k = to[k]; return k; };
    vector<double> p2(nn), d2(nn);
    for (int k = 0; k < ncells; ++k) if (live[k]) { p2[nid[k]] = cpts[k]; d2[nid[k]] = cdeg[k]; }
    for (int x = 0; x < n; ++x) cell[x] = nid[root(cell[x])];
    cn.assign((size_t)nn * nn, 0.0);
    for (int k = 0; k < ncells; ++k)
      if (live[k])
        for (int l = 0; l < ncells; ++l)
          if (live[l] && cnt[(size_t)k * ncells + l]) cn[(size_t)nid[k] * nn + nid[l]] = (double)cnt[(size_t)k * ncells + l];
    ncells = nn;
    cpts.swap(p2);
    cdeg.swap(d2);
  }
  if (ncells < 2) {
    info[1] = ncells;
    if (hprof) fprintf(stderr, "het_trim: cells: merged into one cell: the one pass\n");
    return one_pass();
  }
  // one cell with more than half of the work (a dense cluster merged whole): the cells cannot localise or share that
  // work (v39: Gaussian mixture 3x10^5 points, 59% of the edges in one cell: 1.22x the one pass; v41, with the dense
  // cell's rows fixed: 0.98-1.0x at 10^5-3x10^5 points and 1.11x at 10^6, 2 threads).  v45, with the flood merging, 2
  // threads: 10^5 points 1.12x, 3x10^5 1.04x, 10^6 (44.7 M edges) 0.90x the one pass (0.99x without the flood
  // merging), but at 3560 MB peak against the one pass's 3085 MB (the edges by vertex, the subproblem arrays of the
  // dense cell and its own trimming): the one pass still.  HET_CELLS_BIG: the share (0.5; 1: never).  Checked before
  // anything of size M is built (the flood merging only joins cells), and again after the flood merging.
  // v46: from 2^19 points on, the cells all the same (HET_CELLS_BIG_N): the large cell reads the edges into arrays of
  // the exact size, freed early, the CSR is made only for the other cells (10^6 mixture: 2875 MB peak against the one
  // pass's 3085), and the gated flood merging still makes a cluster's core whole.  2 threads, hints as hetph makes
  // them: Gaussian mixture 10^6 0.87x the one pass, 6x10^5 0.99x (0.90 / 0.95 with both on v46's hint rule), but 3x10^5
  // 0.98-0.99x and 10^5 1.02-1.06x: the one pass below.
  // v47: from 2^18 points.  The measured cause: the one pass's time per edge grows with n (one thread, the mixture:
  // 0.52, 0.86 and 1.31 us at 10^5, 3x10^5 and 6x10^5 points), while the large cell's subproblem stays near its own
  // points (59-65% of the work in every size).  With v47's code the cells against the one pass (2 threads, an A/A line
  // beside): 10^5 1.05 (A/A 0.97), 2x10^5 1.00 (1.00), 3x10^5 0.94 (0.99); 6x10^5 0.86 (one round).
  double big_max = 0.5;
  if (const char* s = std::getenv("HET_CELLS_BIG")) big_max = std::atof(s);
  long long big_n = 1LL << 18;
  if (const char* s = std::getenv("HET_CELLS_BIG_N")) big_n = std::atoll(s);
  auto one_big = [&]() {
    if ((long long)n >= big_n) return false;
    double tot = 0, big = 0;
    for (int i = 0; i < ncells; ++i) { tot += cdeg[i]; big = std::max(big, cdeg[i]); }
    if (!(big_max < 1.0 && big > big_max * tot)) return false;
    info[0] = 0;
    info[1] = ncells;
    if (hprof)
      fprintf(stderr, "het_trim: cells: one cell holds %.0f%% of the edges after merging: the one pass\n", 100.0 * big / tot);
    return true;
  };
  if (one_big()) return one_pass();
  uvector<int> off, inc;  // (unused here: the subproblems come from the coordinates)
  // v45: the other cells each vertex has a neighbour in (aoff / acl), from the edges between two cells: only the edges
  // between two boundary vertices are read (bnd: a neighbour in another given cell; merging only joins cells).  For the
  // flood merging and the cells' adjacency and halo estimate below (v39-v44: a pass over every vertex's edges).
  vector<int> aoff(n + 1, 0), acl;
  auto adjacent_cells = [&]() {
    // (a boundary vertex's neighbours in other cells, read from the coordinates; every list in the threads' vertex
    // ranges, then joined in vertex order: the order inside a list is never used, only its members)
    const int TT = G.T;
    vector<vector<int>> part(TT);
    vector<int> cntv(n, 0);
    auto job = [&](int t) {
      const int x0 = (int)((long long)n * t / TT), x1 = (int)((long long)n * (t + 1) / TT);
      vector<int> stamp(ncells, -1);
      for (int x = x0; x < x1; ++x) {
        if (!bnd[x]) continue;
        const int cx = cell[x];
        int k = 0;
        G.row_full(x, [&](int y, double) {
          const int cy = cell[y];
          if (bnd[y] && cy != cx && stamp[cy] != x) { stamp[cy] = x; part[t].push_back(cy); ++k; }
        });
        cntv[x] = k;
      }
    };
    if (TT == 1) job(0);
    else {
      vector<std::thread> th;
      for (int t = 1; t < TT; ++t) th.emplace_back(job, t);
      job(0);
      for (auto& h : th) h.join();
    }
    aoff.assign(n + 1, 0);
    for (int x = 0; x < n; ++x) aoff[x + 1] = aoff[x] + cntv[x];
    acl.clear();
    acl.reserve(aoff[n]);
    for (int t = 0; t < TT; ++t) acl.insert(acl.end(), part[t].begin(), part[t].end());
    for (int x = 0; x < n; ++x) bnd[x] = aoff[x + 1] > aoff[x];
  };
  adjacent_cells();
  // v45: cells merged by the flood from their neighbours.  When a cell goes before an adjacent cell, its subproblem
  // holds the edges among its halo vertices on that side all present and fixed (none trimmed yet); they make late
  // joiners for the certificates of the cell's own edges near the border, and the denser the cell, the more own edges
  // each of them reaches (v45, Gaussian mixture 10^6 points, merge_r 32: about 1.5 us more per fixed edge at mean
  // degree 55, 3 us at 100-160, 7 us at 311, 23 us at 595; a dense cluster cut into a core and outer cells by the
  // ratio above (the outer cells just over it) spent 3.0 us per own edge in the core against 2.0 us when whole).
  // H[i][j]: the edges with both ends outside cell i and adjacent to it, with an end in j (those fixed in i's
  // subproblem when i goes before j).  The denser cell of two goes first (the order below), so a cell is flooded by
  // its sparser neighbours: j is merged into its denser neighbour i while H[i][j] x (i's mean degree) / (the edges of
  // i and j) > flood (HET_CELL_FLOOD; the largest first): the flood removed against the merged cell's work.  Merging
  // moves the border outwards, where the density and the flood are lower.  (Against i's edges alone the ratio ran away
  // on a uniform cube 3x10^5: a large cell next to a slightly denser small one always looked flooded, and 64 cells
  // became one of 89 k points and 30 small ones, 2.1x the time.)  Only with merging on (merge_r > 0).
  // Off by default (flood 0): with 6 it made the mixture 10^6 run as cells 0.90x the one pass (0.99x without it) and a
  // dense cube 10^5 (degree 280) one cell (the one pass, 0.93x the cells); but uniform clouds flood their cells as
  // much (ratios 6-17 at degree 85-190), and merging them cost: cube 10^5 at degree 87 1.08x (two pairs), at degree
  // 140 1.36x (with 8: 1.16x; one cell, the one pass, is 1.32x there).  The ratio does not tell a cluster's core
  // from a uniform cloud.
  {
    double flood = 6.0;
    if (const char* s = std::getenv("HET_CELL_FLOOD")) flood = std::atof(s);
    if (merge_r > 0 && flood > 0 && ncells >= 2) {
      const double tf = het_now();
      const int nc = ncells;
      vector<double> H((size_t)nc * nc, 0.0), inner(nc, 0.0);
      for (int i = 0; i < nc; ++i) {
        double cr = 0;
        for (int k = 0; k < nc; ++k) cr += cn[(size_t)i * nc + k];
        inner[i] = (cdeg[i] - cr) / 2;
      }
      {
        // a boundary vertex in one word: its cell (12 bits; ncells <= 4096), the number of its other cells (3 bits; 7:
        // more than 4, then the list) and up to 4 of them (12 bits each)
        vector<uint64_t> sg(n, 0);
        for (int x = 0; x < n; ++x) {
          const int a = aoff[x], k = aoff[x + 1] - a;
          if (!k) continue;
          uint64_t w = (uint64_t)cell[x] | ((uint64_t)(k > 4 ? 7 : k) << 12);
          if (k <= 4)
            for (int t = 0; t < k; ++t) w |= (uint64_t)acl[a + t] << (15 + 12 * t);
          sg[x] = w;
        }
        // the edges in ranges over the threads, a matrix each (summed: counts, so the same for any split)
        // (the pairs from the coordinates, the grid's cell ranges over its threads, a matrix each)
        const int TF = (nc <= 1024) ? G.T : 1;
        vector<vector<double>> Hs(TF - 1, vector<double>((size_t)nc * nc, 0.0));
        auto job = [&](int t) {
          double* Ht = t == 0 ? H.data() : Hs[t - 1].data();
          const int g0 = TF == 1 ? 0 : G.rb[t], g1 = TF == 1 ? G.rb[G.T] : G.rb[t + 1];
          for (int gc = g0; gc < g1; ++gc)
          for (int x = G.start[gc]; x < G.start[gc + 1]; ++x) {
          if (!bnd[x]) continue;
          G.row(gc, x, [&](int y, double) {
            if (!bnd[y]) return;
            const uint64_t sx = sg[x], sy = sg[y];
            const int cx = (int)(sx & 4095), cy = (int)(sy & 4095);
            const int nx = (int)((sx >> 12) & 7), ny = (int)((sy >> 12) & 7);
            auto hit = [&](int p) {
              if (p == cy) return;  // (p is never cx)
              bool in = false;
              if (ny <= 4) {
                for (int b = 0; b < ny && !in; ++b) in = (int)((sy >> (15 + 12 * b)) & 4095) == p;
              } else {
                for (int t2 = aoff[y]; t2 < aoff[y + 1] && !in; ++t2) in = acl[t2] == p;
              }
              if (!in) return;
              Ht[(size_t)p * nc + cx] += 1;
              if (cy != cx) Ht[(size_t)p * nc + cy] += 1;
            };
            if (nx <= 4) {
              for (int a = 0; a < nx; ++a) hit((int)((sx >> (15 + 12 * a)) & 4095));
            } else {
              for (int t2 = aoff[x]; t2 < aoff[x + 1]; ++t2) hit(acl[t2]);
            }
          });
          }
        };
        if (TF == 1) job(0);
        else {
          vector<std::thread> th;
          for (int t = 1; t < TF; ++t) th.emplace_back(job, t);
          job(0);
          for (auto& h : th) h.join();
          for (auto& Ht : Hs)
            for (size_t k = 0; k < Ht.size(); ++k) H[k] += Ht[k];
        }
      }
      vector<double> pts(cpts), ends(cdeg);
      vector<char> on(nc, 1);
      vector<int> to(nc);
      for (int i = 0; i < nc; ++i) to[i] = i;
      // i before j: the larger mean degree, then the smaller index (the visiting order below)
      auto before = [&](int i, int j) {
        const double a = ends[i] * pts[j], b = ends[j] * pts[i];
        return a > b || (a == b && i < j);
      };
      vector<double> E(nc);  // a cell's edges (with an end in it)
      for (int i = 0; i < nc; ++i) {
        E[i] = inner[i];
        for (int k = 0; k < nc; ++k) E[i] += cn[(size_t)i * nc + k];
      }
      // v46: the merge must leave a cell denser than its surroundings: the merged cell's mean degree at least kappa
      // times its neighbours' (weighted by the edges to them; HET_CELL_CONTRAST, default 1.25).  A cluster's core and
      // its shell pass it (1.26-2.41 on the Gaussian mixtures), the cells of a uniform cloud do not (0.95-1.02).
      double kappa = 1.25;
      if (const char* s = std::getenv("HET_CELL_CONTRAST")) kappa = std::atof(s);
      vector<double> S(nc, 0.0), W(nc, 0.0);  // sum over the neighbours of the edges to them x their degree, and of the edges
      auto sw = [&](int i) {
        double sa = 0, wa = 0;
        const double* ci = &cn[(size_t)i * nc];
        for (int k = 0; k < nc; ++k)
          if (ci[k] > 0 && on[k] && k != i) { sa += ci[k] * ends[k] / std::max(1.0, pts[k]); wa += ci[k]; }
        S[i] = sa;
        W[i] = wa;
      };
      auto dense_inside = [&](int i, int j) {
        if (!(kappa > 0)) return true;
        const double cij = cn[(size_t)i * nc + j];
        const double di = ends[i] / std::max(1.0, pts[i]), dj = ends[j] / std::max(1.0, pts[j]);
        const double Sm = S[i] + S[j] - cij * (di + dj), Wm = W[i] + W[j] - 2 * cij;
        if (!(Wm > 0.5) || !(Sm > 0)) return true;  // (no other neighbours)
        const double dm = (ends[i] + ends[j]) / std::max(1.0, pts[i] + pts[j]);
        return dm * Wm >= kappa * Sm;
      };
      auto row = [&](int i, int& bj) {  // i's largest flood ratio and the neighbour giving it
        bj = -1;
        if (!on[i] || pts[i] <= 0) return 0.0;
        const double* ci = &cn[(size_t)i * nc];
        const double d = ends[i] / pts[i];
        double best = 0;
        for (int j = 0; j < nc; ++j)
          if (ci[j] > 0 && on[j] && j != i && before(i, j)) {
            const double q = H[(size_t)i * nc + j] * d / std::max(1.0, E[i] + E[j] - ci[j]);
            if (q > best && dense_inside(i, j)) { best = q; bj = j; }
          }
        return best;
      };
      for (int i = 0; i < nc; ++i) sw(i);
      vector<double> bq(nc);
      vector<int> bj(nc);
      for (int i = 0; i < nc; ++i) bq[i] = row(i, bj[i]);
      vector<int> mark(nc, -1);
      int merges = 0;
      // v47: the cells' adjacency before the merges (for the schedule check below, simulated for 2 threads whatever the
      // threads asked: the cells, and so the decisions, stay the same for every thread count)
      const int TS = 2;
      vector<double> cn0, inner0, H0, E0;  // (the edges between cells and inside them, the floods, before the merges)
      if (TS > 1 && nc <= 2048) {
        cn0 = cn;
        inner0 = inner;
        H0 = H;
        E0 = E;
      }
      for (;;) {
        int i = -1;
        double best = flood;
        for (int k = 0; k < nc; ++k) if (on[k] && bq[k] > best) { best = bq[k]; i = k; }
        if (i < 0) break;
        const int j = bj[i];
        if (hprof)
          fprintf(stderr, "het_trim: cells: flood %.1f: cell %d (%.0f points, mean degree %.0f) joins cell %d (%.0f points, "
                  "mean degree %.0f)\n", best, j, pts[j], ends[j] / std::max(1.0, pts[j]), i, pts[i],
                  ends[i] / std::max(1.0, pts[i]));
        inner[i] += inner[j] + cn[(size_t)i * nc + j];
        E[i] += E[j] - cn[(size_t)i * nc + j];
        pts[i] += pts[j]; ends[i] += ends[j];
        pts[j] = ends[j] = inner[j] = E[j] = 0;
        on[j] = 0;
        to[j] = i;
        ++merges;
        for (int k = 0; k < nc; ++k) {
          if (k == i || k == j) continue;
          const size_t ik = (size_t)i * nc + k, jk = (size_t)j * nc + k, ki = (size_t)k * nc + i, kj = (size_t)k * nc + j;
          cn[ik] += cn[jk]; cn[ki] = cn[ik];
          H[ki] += H[kj];  // (j's edges near k: now the merged cell's)
          H[ik] += H[jk];  // (the edges near j: now near the merged cell; those near both count twice)
          cn[jk] = cn[kj] = H[jk] = H[kj] = 0;
        }
        cn[(size_t)i * nc + j] = cn[(size_t)j * nc + i] = H[(size_t)i * nc + j] = H[(size_t)j * nc + i] = 0;
        bq[j] = 0;
        bj[j] = -1;
        // the merged cell's degree and edges changed: the sums of it and its neighbours, then the rows of those and of
        // their neighbours (whose gates read those sums), and of the cells that pointed at i or j
        vector<int> A(1, i);
        for (int k = 0; k < nc; ++k) if (on[k] && k != i && cn[(size_t)i * nc + k] > 0) A.push_back(k);
        for (int k : A) sw(k);
        for (int k : A) {
          mark[k] = merges;
          for (int l = 0; l < nc; ++l) if (on[l] && cn[(size_t)k * nc + l] > 0) mark[l] = merges;
        }
        for (int k = 0; k < nc; ++k)
          if (on[k] && (mark[k] == merges || bj[k] == j || bj[k] == i)) bq[k] = row(k, bj[k]);
      }
      // v47: the merges must not lengthen the cells' schedule much.  A merged cell runs on one thread unless it holds 1/T
      // of the work left (as the cells' scheduler below decides), so merged cores next to each other run one after the
      // other: 2 Gaussian blobs of sigma 0.1 in 3x10^5 points, 4 merges made two cores of 37500 points that ran 7.0 s
      // and 5.0 s on one thread each, one after the other (1.36x the cells without the merges), while the 10^6 mixture's
      // merges made its second cluster one cell that runs on all threads after the core (0.93x).  So the schedule is
      // simulated as the scheduler runs it (colours by density, the reference order, a cell's time its own edges --
      // those inside it and those to later neighbours --, its threads by edge ends: all when nothing else can run or it
      // holds 1/T of the work left, k threads 1 + (k - 1) / 2 times as fast), with the merges and without.  The merges
      // stay if the time is at most 1.10 times that without: the simulation leaves out what the merges save (the
      // neighbours' flood) and finds the 10^6 mixture's merges 7.6% longer (they save 7.6%), the sigma 0.1 blobs' 21%
      // longer (HET_CELL_SCHED: the factor; 0: no check).  Not caught: wider blobs where the merged cores cost more per
      // edge than the simulation says (sigma 0.06-0.08: 5-12% slower than without the merges, simulated 1.00-1.06).
      double ms_with = -1, ms_without = -1, sched_max = 1.10;
      if (const char* sc = std::getenv("HET_CELL_SCHED")) sched_max = std::atof(sc);
      if (merges && TS > 1 && sched_max > 0 && !cn0.empty()) {
        // (a cell's time: its own edges, those inside it and those to later neighbours (the earlier cell of two owns
        // the edges between them); the threads as the scheduler gives them, by edge ends)
        auto makespan = [&](const vector<int>& ids, const vector<double>& cnv, const vector<double>& inn,
                            const vector<double>& wv, const vector<double>& pv, const vector<double>& Hv,
                            const vector<double>& Ev, double phi) -> double {
          auto adjf = [&](int a, int b) { return cnv[(size_t)a * nc + b] > 0; };
          const int m = (int)ids.size();
          if (m == 0) return 0.0;
          vector<int> vis(m);
          for (int a = 0; a < m; ++a) vis[a] = a;
          std::stable_sort(vis.begin(), vis.end(), [&](int a, int b) {
            return wv[ids[a]] * pv[ids[b]] > wv[ids[b]] * pv[ids[a]];
          });
          vector<int> col(m, -1), vpos(m), used(m + 1, -1);
          for (int k = 0; k < m; ++k) vpos[vis[k]] = k;
          for (int a : vis) {
            for (int b = 0; b < m; ++b)
              if (b != a && col[b] >= 0 && adjf(ids[a], ids[b])) used[col[b]] = a;
            int q = 0;
            while (used[q] == a) ++q;
            col[a] = q;
          }
          vector<int> by(m), rk(m);
          for (int a = 0; a < m; ++a) by[a] = a;
          std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
            return col[a] < col[b] || (col[a] == col[b] && vpos[a] < vpos[b]);
          });
          for (int k = 0; k < m; ++k) rk[by[k]] = k;
          vector<int> np(m, 0);
          vector<vector<int>> sc(m);
          vector<double> own(m, 0.0);
          for (int a = 0; a < m; ++a) {
            own[a] = inn[ids[a]];
            double fl = 0;
            for (int b = 0; b < m; ++b)
              if (b != a && adjf(ids[a], ids[b])) {
                if (rk[b] < rk[a]) { ++np[a]; sc[b].push_back(a); }
                else { own[a] += cnv[(size_t)ids[a] * nc + ids[b]]; fl += Hv[(size_t)ids[a] * nc + ids[b]]; }
              }
            // the flood of the later neighbours' edges (still there when this cell runs) in its links
            const double da = wv[ids[a]] / std::max(1.0, pv[ids[a]]);
            own[a] *= 1.0 + phi * da * fl / std::max(1.0, Ev[ids[a]]);
          }
          double rest = 0;
          for (int a = 0; a < m; ++a) rest += wv[ids[a]];
          vector<int> ready;
          for (int a = 0; a < m; ++a) if (np[a] == 0) ready.push_back(a);
          // running cells: (finish time, cell, threads)
          std::priority_queue<std::tuple<double, int, int>, vector<std::tuple<double, int, int>>,
                              std::greater<std::tuple<double, int, int>>> run;
          double now = 0;
          int busy = 0, left = m;
          while (left > 0) {
            while (!ready.empty() && busy < TS) {
              auto it = std::min_element(ready.begin(), ready.end(), [&](int a, int b) { return rk[a] < rk[b]; });
              const int a = *it;
              *it = ready.back();
              ready.pop_back();
              int k = 1;
              if (TS - busy > 1 && ((ready.empty() && run.empty()) || wv[ids[a]] * TS >= rest)) k = TS - busy;
              rest -= wv[ids[a]];
              busy += k;
              run.push({now + own[a] / (1.0 + 0.5 * (k - 1)), a, k});
            }
            if (run.empty()) break;  // (cannot happen: a cell is always ready or running)
            const auto [t, a, k] = run.top();
            run.pop();
            now = t;
            busy -= k;
            --left;
            for (int b : sc[a]) if (--np[b] == 0) ready.push_back(b);
          }
          return now;
        };
        vector<int> ids0(nc), ids1;
        for (int k = 0; k < nc; ++k) ids0[k] = k;
        for (int k = 0; k < nc; ++k) if (on[k]) ids1.push_back(k);
        // (HET_CELL_PHI: a weight for the flood of the later neighbours' edges in a cell's time, 0 by default: with it the
        // simulation found the merges of every blob cloud shorter, the wide blobs' too, where they cost 5-12%)
        double phi = 0.0;
        if (const char* sp = std::getenv("HET_CELL_PHI")) phi = std::atof(sp);
        ms_without = makespan(ids0, cn0, inner0, cdeg, cpts, H0, E0, phi);
        ms_with = makespan(ids1, cn, inner, ends, pts, H, E, phi);
        if (hprof)
          fprintf(stderr, "het_trim: cells: the schedule with the %d merges %.3g, without %.3g (own edges, x %.3f): %s\n",
                  merges, ms_with, ms_without, ms_with / std::max(1e-300, ms_without),
                  ms_with <= sched_max * ms_without ? "kept" : "undone");
        if (ms_with > sched_max * ms_without) merges = 0;
      }
      if (merges) {
        vector<int> nid(nc, -1);
        int nn = 0;
        for (int k = 0; k < nc; ++k) if (on[k]) nid[k] = nn++;
        auto root = [&](int k) { while (to[k] != k) k = to[k]; return k; };
        vector<double> p2(nn), d2(nn);
        for (int k = 0; k < nc; ++k) if (on[k]) { p2[nid[k]] = pts[k]; d2[nid[k]] = ends[k]; }
        vector<int> cm(nc);
        for (int k = 0; k < nc; ++k) cm[k] = nid[root(k)];
        for (int x = 0; x < n; ++x) cell[x] = cm[cell[x]];
        ncells = nn;
        cpts.swap(p2);
        cdeg.swap(d2);
        // the lists on the merged cells: mapped, without the vertex's own cell, each cell once
        int w = 0;
        vector<int> stamp(nn, -1);
        for (int x = 0; x < n; ++x) {
          const int a = aoff[x], b = aoff[x + 1], cx = cell[x];
          aoff[x] = w;
          stamp[cx] = x;
          for (int t = a; t < b; ++t) {
            const int q = cm[acl[t]];
            if (stamp[q] != x) { stamp[q] = x; acl[w++] = q; }
          }
          bnd[x] = w > aoff[x];
        }
        aoff[n] = w;
        acl.resize(w);
      }
      if (hprof)
        fprintf(stderr, "het_trim: cells: %d merged by their flood: %d cells (%.3f s)\n", merges, ncells, het_now() - tf);
    }
  }
  info[1] = ncells;
  // (a late one pass: the arrays above released first)
  auto release = [&]() {
    uvector<int>().swap(inc);  // (v46: none made yet here)
    uvector<int>().swap(off);
    vector<int>().swap(acl);
    vector<int>().swap(aoff);
    vector<double>().swap(cn);
  };
  if (ncells < 2) {
    if (hprof) fprintf(stderr, "het_trim: cells: merged into one cell: the one pass\n");
    release();
    return one_pass();
  }
  if (one_big()) {
    release();
    return one_pass();
  }
  // cell adjacency, and the estimate: every vertex counted once more for each other cell it has a neighbour in
  vector<uint8_t> adj((size_t)ncells * ncells, 0);
  const long long halo_pairs = (long long)acl.size();
  for (int x = 0; x < n; ++x) {
    const int cx = cell[x];
    for (int t = aoff[x]; t < aoff[x + 1]; ++t) adj[(size_t)cx * ncells + acl[t]] = adj[(size_t)acl[t] * ncells + cx] = 1;
  }
  vector<int>().swap(acl);
  vector<int>().swap(aoff);
  const double halo_est = (double)(n + halo_pairs) / n;
  info[7] = (long long)std::llround(1000.0 * halo_est);
  if (halo_est > max_halo) {
    if (hprof)
      fprintf(stderr, "het_trim: cells: %d cells, vertices with neighbours %.2f x n > %.2f: the one pass\n", ncells,
              halo_est, max_halo);
    release();
    return one_pass();
  }
  info[0] = 1;
  // greedy colouring, the densest cells first (they then come first in the reference order, and a sparser neighbour
  // finds their edges already trimmed); reference order = (colour, that visiting order)
  vector<int> visit(ncells);
  for (int i = 0; i < ncells; ++i) visit[i] = i;
  std::stable_sort(visit.begin(), visit.end(), [&](int a, int b) { return cdeg[a] * cpts[b] > cdeg[b] * cpts[a]; });
  vector<int> col(ncells, -1), vpos(ncells);
  for (int k = 0; k < ncells; ++k) vpos[visit[k]] = k;
  int ncol = 0;
  {
    vector<int> used(ncells + 1, -1);
    for (int i : visit) {
      for (int j = 0; j < ncells; ++j)
        if (adj[(size_t)i * ncells + j] && col[j] >= 0) used[col[j]] = i;
      int q = 0;
      while (used[q] == i) ++q;
      col[i] = q;
      ncol = std::max(ncol, q + 1);
    }
  }
  info[2] = ncol;
  vector<int> byrank(ncells), rank(ncells);
  for (int i = 0; i < ncells; ++i) byrank[i] = i;
  std::stable_sort(byrank.begin(), byrank.end(), [&](int a, int b) {
    return col[a] < col[b] || (col[a] == col[b] && vpos[a] < vpos[b]);
  });
  for (int k = 0; k < ncells; ++k) rank[byrank[k]] = k;
  // dependencies: adjacent cells earlier in the reference order
  vector<int> npred(ncells, 0), depth(ncells, 1);
  vector<vector<int>> succ(ncells);
  for (int k = 0; k < ncells; ++k) {
    const int i = byrank[k];
    for (int j = 0; j < ncells; ++j)
      if (adj[(size_t)i * ncells + j] && rank[j] < k) {
        ++npred[i];
        succ[j].push_back(i);
        depth[i] = std::max(depth[i], depth[j] + 1);
      }
  }
  for (int i = 0; i < ncells; ++i) info[8] = std::max<long long>(info[8], depth[i]);
  // vertices of every cell
  uvector<int> coff(ncells + 1), cver(n);
  {
    vector<int> cnt(ncells, 0);
    for (int x = 0; x < n; ++x) ++cnt[cell[x]];
    coff[0] = 0;
    for (int i = 0; i < ncells; ++i) coff[i + 1] = coff[i] + cnt[i];
    vector<int> pos(coff.begin(), coff.end() - 1);
    for (int x = 0; x < n; ++x) cver[pos[cell[x]]++] = x;  // (increasing labels within a cell)
  }
  // the kept edges of every cell done (keys x * n + y, x < y, increasing; values beside), and a hash table of them: an
  // edge owned by a cell done is present iff kept (written by its cell before its successors are released, read only
  // after)
  vector<vector<uint64_t>> kkeys(ncells);
  vector<vector<double>> kvals(ncells);
  vector<vector<uint64_t>> khash(ncells);
  auto kmix = [](uint64_t x) -> uint64_t { x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; return x; };
  auto make_khash = [&](int i) {
    const vector<uint64_t>& K = kkeys[i];
    size_t H = 4;
    while (H < 2 * K.size() + 2) H <<= 1;
    vector<uint64_t>& T = khash[i];
    T.assign(H, ~uint64_t(0));
    for (uint64_t key : K) {
      size_t h = kmix(key) & (H - 1);
      while (T[h] != ~uint64_t(0)) h = (h + 1) & (H - 1);
      T[h] = key;
    }
  };
  int T = threads;
  if (T < 0) T = -T;
  if (T == 0) T = (int)std::thread::hardware_concurrency();
  T = std::max(1, std::min(T, ncells));
  info[11] = T;
  std::mutex mu;
  std::condition_variable cv;
  vector<int> ready;  // cells whose earlier neighbours are done (taken by rank)
  for (int i = 0; i < ncells; ++i) if (npred[i] == 0) ready.push_back(i);
  int left = ncells, running = 0, busy = 0;  // (busy: threads in use: never more than T)
  double rest = 0;  // work not started (sum of degrees of the cells' vertices)
  for (int i = 0; i < ncells; ++i) rest += cdeg[i];
  long long st_sum[9] = {0};
  long long wide = 0;  // cells run with all threads
  long long sub_v = 0, sub_e = 0, max_v = 0, max_e = 0;
  double sub_t = 0;
  const bool clog = std::getenv("HET_CELLS_LOG") != nullptr;  // (v39: one line per cell)
  // v46: a cell with this share of the edge ends or more reads the edges themselves (HET_CELL_SCAN; 0: every cell)
  double scan_share = 0.25;
  if (const char* sc = std::getenv("HET_CELL_SCAN")) scan_share = std::atof(sc);
  auto worker = [&]() {
    t_quiet = true;
    vector<int> loc(n, -1), S, lu, lv, lh;
    vector<double> lw, XS;
    vector<uint8_t> fx, kp;
    vector<uint32_t> gmark(G.start.empty() ? 1 : G.start.size(), 0);  // (v49: the grid cells of the subproblem)
    uint32_t gstamp = 0;
    long long st[9];
    long long my_v = 0, my_e = 0, my_mv = 0, my_me = 0, my_st[9] = {0};
    double my_t = 0;
    for (;;) {
      int i = -1, nthr = 1;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return (!ready.empty() && busy < T) || left == 0; });
        if (left == 0) break;
        auto it = std::min_element(ready.begin(), ready.end(), [&](int a, int b) { return rank[a] < rank[b]; });
        i = *it;
        *it = ready.back();
        ready.pop_back();
        // all threads for this cell when nothing else can run now, or when it is at least 1/T of the work left (its
        // decisions do not depend on the threads); else one
        if (T - busy > 1 && ((ready.empty() && running == 0) || cdeg[i] * T >= rest)) { nthr = -(T - busy); ++wide; }
        rest -= cdeg[i];
        ++running;
        busy += nthr < 0 ? -nthr : 1;
      }
      const double t0 = het_now();
      // v46: a large cell (a quarter of the edge ends or more) reads the edges themselves, in three passes (its
      // vertices' neighbours, its edges counted, then filled) into arrays of the exact size, freed after it, the
      // endpoints and hints as soon as its trimming has read them; the others read the CSR, made on first need.  (The
      // 10^6 mixture as cells peaked at 3560 MB with v45's way: the CSR, the doubling vectors, all of the arrays
      // through the dense cell's trimming.)  The edges come in the input's order either way for inputs listed by
      // their lower end (hetpy's): the same subproblems.
      const bool big = cdeg[i] >= scan_share * 2.0 * (double)M;
      // an edge xy at a vertex of this subproblem: own (this cell is the earlier of its ends' cells), owned by a cell not
      // run yet (fixed, present), or by a cell done (present iff it kept it); both ends' cells are this one or adjacent
      // to it, never running now
      auto owner = [&](int x, int y) { const int cx = cell[x], cy = cell[y]; return rank[cx] <= rank[cy] ? cx : cy; };
      auto present = [&](int x, int y, int ow) -> bool {
        if (ow == i || rank[ow] > rank[i]) return true;
        const vector<uint64_t>& T = khash[ow];
        const uint64_t key = (uint64_t)std::min(x, y) * (uint64_t)n + (uint64_t)std::max(x, y);
        const size_t H = T.size();
        for (size_t h = kmix(key) & (H - 1);; h = (h + 1) & (H - 1)) {
          if (T[h] == key) return true;
          if (T[h] == ~uint64_t(0)) return false;
        }
      };
      // the subproblem: the cell's vertices and their neighbours through present edges
      S.clear();
      for (int k = coff[i]; k < coff[i + 1]; ++k) { const int x = cver[k]; loc[x] = 0; S.push_back(x); }
      for (int k = coff[i]; k < coff[i + 1]; ++k) {  // (only a boundary vertex has neighbours in another cell)
        const int x = cver[k];
        if (!bnd[x]) continue;
        G.row_full(x, [&](int y, double) { if (loc[y] < 0 && present(x, y, owner(x, y))) { loc[y] = 0; S.push_back(y); } });
      }
      std::sort(S.begin(), S.end());  // (labels in the input's order: ties of equal values as in the one pass)
      for (int k = 0; k < (int)S.size(); ++k) loc[S[k]] = k;
      // its edges: present, both ends in S, each once from its lower end, the higher ends increasing (the order in which
      // het_trim_cells_impl reads them from the edge list); fixed unless this cell owns it
      lu.clear(); lv.clear(); lw.clear(); fx.clear(); lh.clear();
      // (v49: the grid cells that hold a vertex of S are stamped; the others' points are not computed)
      if (++gstamp == 0) { std::fill(gmark.begin(), gmark.end(), 0); gstamp = 1; }
      for (int x : S) gmark[G.gcell[x]] = gstamp;
      auto emit = [&](auto&& g) {
        for (int k = 0; k < (int)S.size(); ++k) {
          const int x = S[k];
          G.row_if(G.gcell[x], x, [&](int c2) { return gmark[c2] == gstamp; }, [&](int y, double val) {
            if (loc[y] < 0) return;
            const int ow = owner(x, y);
            if (present(x, y, ow)) g(k, loc[y], val, ow != i);
          });
        }
      };
      emit([&](int a, int b, double val, bool fix) { lu.push_back(a); lv.push_back(b); lw.push_back(val); fx.push_back(fix); });
      const int m = (int)lu.size();
      g_cph[4] += (long long)((het_now() - t0) * 1e9);  // (v48, HET_PROF: the subproblem's making)
      bool any = false;
      for (int k = 0; k < m && !any; ++k) any = !fx[k];
      if (any) {
        // hints from the subproblem's own points (as het_mid_hints on the whole cloud, on this part of it)
        const int* hp = nullptr;
        if (hints_on) {
          XS.resize(S.size() * (size_t)d);
          for (size_t k = 0; k < S.size(); ++k)
            for (int t = 0; t < d; ++t) XS[k * d + t] = G.xs[(size_t)t * n + S[k]];
          lh.resize(m);
          if (het_mid_hints_impl((int)S.size(), d, XS.data(), m, lu.data(), lv.data(), thr, nthr < 0 ? -nthr : 1,
                                 lh.data(), hint_maxdim) > 0)
            hp = lh.data();
        }
        kp.assign(m, 1);
        std::fill(st, st + 9, 0);
        const std::function<void()> rel = [&]() {
          vector<int>().swap(lu);
          vector<int>().swap(lv);
          vector<int>().swap(lh);
        };
        het_trim_impl((int)S.size(), m, lu.data(), lv.data(), lw.data(), qmask, limits, nthr, kp.data(), st, fx.data(),
                      hp, big ? &rel : nullptr);
        // the kept own edges (in the order above: keys increasing); the endpoints read again from the coordinates
        // when a large cell's arrays went back during its trimming
        vector<uint64_t>& KK = kkeys[i];
        vector<double>& KV = kvals[i];
        if (!lu.empty() || m == 0) {
          for (int k = 0; k < m; ++k)
            if (!fx[k] && kp[k]) { KK.push_back((uint64_t)S[lu[k]] * (uint64_t)n + (uint64_t)S[lv[k]]); KV.push_back(lw[k]); }
        } else {
          int k = 0;
          emit([&](int a, int b, double val, bool fix) {
            if (!fix && kp[k]) { KK.push_back((uint64_t)S[a] * (uint64_t)n + (uint64_t)S[b]); KV.push_back(val); }
            ++k;
          });
        }
        for (int k = 1; k < 9; ++k) my_st[k] += st[k];
      }
      make_khash(i);  // (before the successors are released)
      for (int x : S) loc[x] = -1;
      long long own = 0;
      if (clog) for (int k = 0; k < m; ++k) own += !fx[k];
      if (big) {  // (the arrays of a large cell back now)
        vector<int>().swap(lu); vector<int>().swap(lv); vector<int>().swap(lh); vector<double>().swap(XS);
        vector<double>().swap(lw);
        vector<uint8_t>().swap(fx); vector<uint8_t>().swap(kp);
      }
      if (clog) {
        std::lock_guard<std::mutex> lk(mu);
        fprintf(stderr, "het_trim: cell %d (rank %d, colour %d): %d points, mean degree %.0f; subproblem %zu vertices %d "
                "edges, %lld its own; %d threads; %.3f s\n", i, rank[i], col[i], coff[i + 1] - coff[i],
                cdeg[i] / std::max(1.0, cpts[i]), S.size(), m, own, nthr < 0 ? -nthr : nthr, het_now() - t0);
      }
      my_v += (long long)S.size();
      my_e += m;
      my_mv = std::max<long long>(my_mv, (long long)S.size());
      my_me = std::max<long long>(my_me, m);
      my_t += het_now() - t0;
      {
        std::lock_guard<std::mutex> lk(mu);
        --left;
        --running;
        busy -= nthr < 0 ? -nthr : 1;
        for (int j : succ[i]) if (--npred[j] == 0) ready.push_back(j);
      }
      cv.notify_all();
    }
    std::lock_guard<std::mutex> lk(mu);
    for (int k = 1; k < 9; ++k) st_sum[k] += my_st[k];
    sub_v += my_v; sub_e += my_e; max_v = std::max(max_v, my_mv); max_e = std::max(max_e, my_me);
    sub_t += my_t;
    t_quiet = false;
  };
  if (T == 1) worker();
  else {
    vector<std::thread> pool;
    for (int t = 0; t < T; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }
  st_sum[0] = M;
  if (stats_out) for (int k = 0; k < 9; ++k) stats_out[k] = st_sum[k];
  info[3] = sub_v; info[4] = sub_e; info[5] = max_v; info[6] = max_e;
  info[9] = (long long)std::llround(sub_t * 1e6);
  info[10] = (long long)std::llround((het_now() - t_all) * 1e6);
  info[13] = wide;
  long long kept = 0;
  for (int i = 0; i < ncells; ++i) kept += (long long)kkeys[i].size();
  if (hprof) {
    fprintf(stderr, "het_trim: cells: %d cells (%lld before merging), %d colours, chain %lld, %d threads (%lld cells with all "
            "of them); vertices with neighbours %.2f x n (estimate %.2f), subproblem edges %.2f x M, largest %lld vertices "
            "%lld edges; subproblems %.3f s, wall %.3f s; kept %lld of %d\n", ncells, info[12], ncol, info[8], T, wide,
            (double)sub_v / n, halo_est, (double)sub_e / M, max_v, max_e, sub_t, het_now() - t_all, kept, (int)M);
    fprintf(stderr, "het_trim: cells: geometric apexes (v48): %lld given to the subproblems' trimming, %lld static parts by "
            "them (all contexts so far)\n", g_geo_flag.load(), g_geo_hit.load());
    fprintf(stderr, "het_trim: cells: subproblems by phase (all threads, s): making %.3f sort+relabel %.3f weights %.3f "
            "bitsets %.3f main %.3f\n", g_cph[4] / 1e9, g_cph[0] / 1e9, g_cph[1] / 1e9, g_cph[2] / 1e9, g_cph[3] / 1e9);
  }
  out_info();
  // the kept edges of all cells, in the order of the edge list (keys increasing)
  {
    vector<std::pair<uint64_t, double>> all;
    all.reserve(kept);
    for (int i = 0; i < ncells; ++i)
      for (size_t k = 0; k < kkeys[i].size(); ++k) all.push_back({kkeys[i][k], kvals[i][k]});
    std::sort(all.begin(), all.end(), [](const std::pair<uint64_t, double>& a, const std::pair<uint64_t, double>& b) {
      return a.first < b.first;
    });
    out_r.resize(all.size()); out_c.resize(all.size()); out_v.resize(all.size());
    for (size_t k = 0; k < all.size(); ++k) {
      out_r[k] = (int)(all[k].first / (uint64_t)n);
      out_c[k] = (int)(all[k].first % (uint64_t)n);
      out_v[k] = all[k].second;
    }
  }
  return kept;
}

namespace {
thread_local vector<int> g_tp_r, g_tp_c;
thread_local vector<double> g_tp_v;
}  // namespace
// v48: the trimming of a point cloud by cells without its edge list (het_trim_points_cells_impl above).  X: n points
// of d coordinates in the order hetpy.edges_points_sorted gives (perm applied); thr: the threshold (every pair within
// it is an edge, its value as pdist); cell_in / ncells, max_halo, merge_r, limits, qmask, threads, stats_out, info_out
// as het_trim_cells2; hint_maxdim: the top degree for the hints' rows (-1: no hints).  Returns the number of kept
// edges (then het_trim_points_take copies them out, in the edge list's order: rows, then columns, increasing), or -1
// for coordinates or a threshold not finite, -2 for points not in that order, -3 for more than 2^31 - 1 edges.
extern "C" long long het_trim_points_cells(int n, int d, const double* X, double thr, int qmask, const int* limits,
                                           int threads, long long* stats_out, const int* cell_in, int ncells,
                                           double max_halo, double merge_r, long long* info_out, int hint_maxdim) {
  return het_trim_points_cells_impl(n, d, X, thr, qmask, limits, threads, stats_out, cell_in, ncells, max_halo, merge_r,
                                    info_out, hint_maxdim, g_tp_r, g_tp_c, g_tp_v);
}
extern "C" long long het_trim_points_take(int* r, int* c, double* v) {
  const long long K = (long long)g_tp_r.size();
  if (K) {
    std::memcpy(r, g_tp_r.data(), sizeof(int) * (size_t)K);
    std::memcpy(c, g_tp_c.data(), sizeof(int) * (size_t)K);
    std::memcpy(v, g_tp_v.data(), sizeof(double) * (size_t)K);
  }
  vector<int>().swap(g_tp_r); vector<int>().swap(g_tp_c); vector<double>().swap(g_tp_v);
  return K;
}

// after het_points_count (same thread): the pairs into r, c, v (as many as it returned)
extern "C" long long het_points_fill(int* r, int* c, double* v) {
  PointGrid& G = g_pg;
  if (G.n < 0) return 0;
  const int T = (int)G.cnt.size();
  vector<long long> off(T + 1, 0);
  for (int p = 0; p < T; ++p) off[p + 1] = off[p] + G.cnt[p];
  if (G.thr >= 0 && G.n >= 2)
    G.for_blocks([&](int p) {
      vector<std::pair<int, double>> row;
      vector<long long> nb, nx;
      long long o = off[p];
      for (int i = G.rb[p]; i < G.rb[p + 1]; ++i) {
        G.row_pairs(i, row, nb, nx);
        for (auto& pr : row) { r[o] = i; c[o] = pr.first; v[o] = pr.second; ++o; }
      }
    });
  const long long M = off[T];
  G = PointGrid();
  return M;
}

// v28: enclosing radius min_i max_j |x_i - x_j| (pdist values) without the matrix: rows from the centre outwards,
// each row scanned from the farthest points inwards and dropped as soon as it reaches the best radius so far.
// For finite coordinates only (hetph falls back to the matrix otherwise).
extern "C" __attribute__((optimize("fp-contract=off"))) double het_points_enclosing_radius(int n, int d,
                                                                                              const double* X) {
  if (n < 2) return 0.0;
  vector<double> mean(d, 0.0);
  for (int i = 0; i < n; ++i) for (int t = 0; t < d; ++t) mean[t] += X[(size_t)i * d + t];
  for (int t = 0; t < d; ++t) mean[t] /= n;
  vector<double> dc(n);
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (int t = 0; t < d; ++t) { const double q = X[(size_t)i * d + t] - mean[t]; s += q * q; }
    dc[i] = std::isnan(s) ? INF : s;
  }
  vector<int> by(n);
  for (int i = 0; i < n; ++i) by[i] = i;
  std::sort(by.begin(), by.end(), [&](int p, int q) { return dc[p] < dc[q] || (dc[p] == dc[q] && p < q); });
  double best = INF;
  for (int ii = 0; ii < n; ++ii) {
    const int i = by[ii];
    double m = -INF;
    for (int jj = n - 1; jj >= 0; --jj) {
      const int j = by[jj];
      if (j == i) continue;
      const double dv = pdist_euclid(X + (size_t)i * d, X + (size_t)j * d, d);
      if (dv > m) { m = dv; if (m >= best) break; }
    }
    best = std::min(best, m);
  }
  return best;
}

// v29: greedy permutation (farthest-point sampling) of a point cloud, for the landmark approximations.
// The first landmark is the point nearest the centroid (smallest index on ties); then repeatedly the point
// farthest from the chosen set (ties: smallest index), until m landmarks are chosen or the next insertion radius
// is <= rmin (or 0: points equal to a landmark are never landmarks).  Distances as in pdist (bit for bit).
// A point's distance to the chosen set only changes when a new landmark c lies closer than that distance, which
// is at most c's insertion radius: so only the points within lambda_c of c are visited, found in a grid that is
// rebuilt with a smaller cell side (1.5 lambda) whenever the insertion radius falls below half the side.
// Outputs (arrays of n): order[k] = k-th landmark (k < returned count), lam[k] = its insertion radius (lam[0] =
// inf), near[i] = the landmark nearest to point i (an index into X; the earliest such landmark), dist[i] = that
// distance; *cover = the largest dist[i] after the last landmark (the covering radius; 0 if every point is one).
namespace {
struct FpsGrid {
  int n = 0, d = 0, k = 0;
  const double* X = nullptr;
  vector<int> axes;
  vector<double> lo;
  vector<long long> ncell;
  double side = 0;
  vector<long long> cell;
  vector<int> start, pts;
  void build(double s) {
    side = s;
    ncell.assign(k, 1);
    for (int a = 0; a < k; ++a) {
      double hi = -INF;
      for (int i = 0; i < n; ++i) hi = std::max(hi, X[(size_t)i * d + axes[a]]);
      ncell[a] = std::max(1LL, (long long)std::floor((hi - lo[a]) / side) + 1);
    }
    long long C = 1;
    for (int a = 0; a < k; ++a) C *= ncell[a];
    cell.assign(n, 0);
    for (int i = 0; i < n; ++i) {
      long long id = 0;
      for (int a = 0; a < k; ++a) {
        long long q = (long long)std::floor((X[(size_t)i * d + axes[a]] - lo[a]) / side);
        q = std::max(0LL, std::min(ncell[a] - 1, q));
        id = id * ncell[a] + q;
      }
      cell[i] = id;
    }
    start.assign(C + 1, 0);
    for (int i = 0; i < n; ++i) ++start[cell[i] + 1];
    for (long long q = 0; q < C; ++q) start[q + 1] += start[q];
    pts.resize(n);
    vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < n; ++i) pts[fill[cell[i]]++] = i;
  }
};
}  // namespace

extern "C" __attribute__((optimize("fp-contract=off"))) int het_greedy(int n, int d, const double* X, int m,
                                                                       double rmin, int* order, double* lam,
                                                                       int* near, double* dist, double* cover) {
  if (n <= 0) { *cover = 0; return 0; }
  m = std::max(1, std::min(m, n));
  vector<double> mean(d, 0.0);
  for (int i = 0; i < n; ++i) for (int t = 0; t < d; ++t) mean[t] += X[(size_t)i * d + t];
  for (int t = 0; t < d; ++t) mean[t] /= n;
  int c0 = 0;
  double b0 = INF;
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (int t = 0; t < d; ++t) { const double q = X[(size_t)i * d + t] - mean[t]; s += q * q; }
    if (s < b0) { b0 = s; c0 = i; }
  }
  for (int i = 0; i < n; ++i) { dist[i] = pdist_euclid(X + (size_t)i * d, X + (size_t)c0 * d, d); near[i] = c0; }
  dist[c0] = 0;
  order[0] = c0;
  lam[0] = INF;
  // max-heap of (distance, index): largest distance first, then smallest index; stale entries skipped
  struct HE { double v; int i; };
  auto cmp = [](const HE& x, const HE& y) { return x.v < y.v || (x.v == y.v && x.i > y.i); };
  vector<HE> heap;
  heap.reserve((size_t)n * 2);
  for (int i = 0; i < n; ++i) if (i != c0) heap.push_back({dist[i], i});
  std::make_heap(heap.begin(), heap.end(), cmp);
  auto top_valid = [&]() -> bool {
    while (!heap.empty() && heap.front().v != dist[heap.front().i]) { std::pop_heap(heap.begin(), heap.end(), cmp); heap.pop_back(); }
    return !heap.empty();
  };
  FpsGrid G;
  G.n = n; G.d = d; G.X = X;
  {
    vector<double> lo(d, INF), hi(d, -INF);
    for (int i = 0; i < n; ++i) for (int t = 0; t < d; ++t) { lo[t] = std::min(lo[t], X[(size_t)i * d + t]); hi[t] = std::max(hi[t], X[(size_t)i * d + t]); }
    for (int t = 0; t < d; ++t) if (hi[t] > lo[t]) G.axes.push_back(t);
    std::sort(G.axes.begin(), G.axes.end(), [&](int p, int q) { return hi[p] - lo[p] > hi[q] - lo[q] || (hi[p] - lo[p] == hi[q] - lo[q] && p < q); });
    if (G.axes.size() > 3) G.axes.resize(3);
    G.k = (int)G.axes.size();
    for (int a = 0; a < G.k; ++a) G.lo.push_back(lo[G.axes[a]]);
  }
  bool have_grid = false;
  int cnt = 1;
  vector<long long> nb, nx;
  while (cnt < m && top_valid()) {
    const HE h = heap.front();
    if (!(h.v > rmin) || !(h.v > 0)) break;  // (every point covered: duplicates are not landmarks)
    std::pop_heap(heap.begin(), heap.end(), cmp);
    heap.pop_back();
    const int c = h.i;
    const double lc = h.v;
    order[cnt] = c;
    lam[cnt] = lc;
    ++cnt;
    dist[c] = 0;
    near[c] = c;
    const double* xc = X + (size_t)c * d;
    // grid with cells of side in [lc, 2 lc) (rebuilt when the radii have halved); neighbouring cells hold every
    // point within lc of c.  Without grid coordinates (all points equal in every coordinate) or with few
    // points left to gain, a plain scan.
    if (G.k > 0 && std::isfinite(lc) && lc > 0 && n > 256) {
      if (!have_grid || lc < G.side / 2) { G.build(lc * 1.5); have_grid = true; }
      long long rem = G.cell[c];
      long long coord[3] = {0, 0, 0};
      for (int a = G.k - 1; a >= 0; --a) { coord[a] = rem % G.ncell[a]; rem /= G.ncell[a]; }
      nb.assign(1, 0);
      for (int a = 0; a < G.k; ++a) {
        nx.clear();
        for (long long base : nb)
          for (int dl = -1; dl <= 1; ++dl) {
            const long long q = coord[a] + dl;
            if (q >= 0 && q < G.ncell[a]) nx.push_back(base * G.ncell[a] + q);
          }
        nb.swap(nx);
      }
      for (long long q : nb)
        for (int t = G.start[q]; t < G.start[q + 1]; ++t) {
          const int i = G.pts[t];
          if (dist[i] == 0) continue;
          const double dv = pdist_euclid(X + (size_t)i * d, xc, d);
          if (dv < dist[i]) { dist[i] = dv; near[i] = c; heap.push_back({dv, i}); std::push_heap(heap.begin(), heap.end(), cmp); }
        }
    } else {
      for (int i = 0; i < n; ++i) {
        if (dist[i] == 0) continue;
        const double dv = pdist_euclid(X + (size_t)i * d, xc, d);
        if (dv < dist[i]) { dist[i] = dv; near[i] = c; heap.push_back({dv, i}); std::push_heap(heap.begin(), heap.end(), cmp); }
      }
    }
  }
  *cover = top_valid() ? heap.front().v : 0.0;
  return cnt;
}
