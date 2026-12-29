# Order 1: light scattered once

Order 1 is the light that scatters exactly once between its Cherenkov element
and the first entry into the glass of an optical module (OM). It keeps the sharp
Cherenkov cone and the forward peak of the phase function, which a truncated
angular series describes badly, so it is computed in coordinate space and
physical time, without the RTE tables of chapter 5. The elements become pencils
({py:func}`~lighthit.prompt_pencils.compress`), the pencils seen from one OM
become groups, and every group reads glass tables of the order-1 light
(chapter 5). The orders 0 and 1 together are computed by
{py:func}`~lighthit.prompt.transport_prompt`. The notebooks
[Order 1](../../notebooks/order1.ipynb),
[Order-1 tables of the glass](../../notebooks/order1_tables.ipynb) and
[Orders 0 and 1](../../notebooks/prompt.ipynb) run each step in the synthetic
medium.

## One pencil

A pencil is a point, a unit direction $\hat s_0$ and a photon weight. Let it
leave the point $\mathbf x$ at the time $t_e$, at distance $r$ from the centre
of an OM and at angle $\theta$ between $\hat s_0$ and the direction to the OM.
The photon flies a distance $a$, scatters by the angle $\chi$ and flies $\rho$
to the OM. The triangle emission point, scattering point, OM gives
$\rho = r\sin\theta/\sin\chi$ and $da/d\chi = r\sin\theta/\sin^2\chi$. The
fluence of order 1 at a point OM is the probability to scatter in $da$ into the
solid angle $1/\rho^2$, attenuated on both flights:

$$
N_1 = \int_0^\infty da\,
      \frac{\mu_s\, e^{-\mu_t S}\, p(\cos\chi)\, A(\hat s_1\!\cdot\hat n)}{\rho^2}
    = \frac{\mu_s}{r\sin\theta}\int_\theta^\pi d\chi\;
      e^{-\mu_t S}\, p(\cos\chi)\, A(\hat s_1\!\cdot\hat n).
$$

Here $S = a + \rho$ is the path, $\mu_s$ and $\mu_t$ are the scattering and
extinction coefficients, $p$ is the phase function, $A(x)$
the acceptance of the OM at the arrival cosine $x$ and $\hat s_1$ the arrival
direction. With $y = \tan(\chi/2)$ the path is linear,
$S = r\cos\theta + r\sin\theta\, y$, $d\chi = 2\,dy/(1 + y^2)$, and the
integral runs over $y \in [\tan(\theta/2), \infty)$
(`order1_integrand` in {py:mod}`lighthit.prompt`). The photon arrives at
$t = t_e + S/v$, with $v$ the group speed.
`test_order1_in_y_is_the_directed_single_scattering_fluence` compares the
integral with the directed single-scattering fluence of
{py:mod}`lighthit.single` within a relative $10^{-12}$ at $r$ = 20, 15, 30 m.

```{figure} ../figures/order1/02-scattering-points.png
:width: 70%

Light per metre of the pencil that reaches the glass (blue) and its arrival
time (orange), against the scattering point $s$, for the brightest pencil of
the notebook ($r$ = 2.8 m). The light falls by more than two orders of
magnitude along the path; most of it comes from the first metres.
```

## Pencils

An element of length $\ell$ is cut into $\lceil \ell/(\texttt{cell\_m}/2)\rceil$
pieces, with `PromptConfig.cell_m` = 0.125 m. The Cherenkov ring of a piece is
sampled at `ring_nodes` = 384 azimuths. A node goes to the bin of its position cell and
its direction pixel on the cube sphere with `pixel_face` = 128 pixels along a
face ($6F^2$ pixels). A bin keeps the light-weighted mean and covariance of
position and direction; the arc of a node and the length of a piece add their
uniform variances. The
total light is kept exactly
(`test_ring_bins_hold_the_moments_of_uniform_rings_on_segments`).

These three numbers are measured on Geant4 electrons in the Baikal-GVD array
against finer pencils (`scripts/route_speed/order1_settings.py`). They keep the
order 1 of electrons of 10 MeV to 1 GeV within 0.1 %. Pencils four times coarser
(0.5 m, 32 pixels, 96 azimuths) miss it by up to 5 %, and by 14 % at one OM of an
electron of 1 TeV. The shower and muon routes take cells of 0.25 m, which keep
that electron within 0.34 %; [prompt.md](https://github.com/NeutrinoHit/LightHit/blob/main/docs/prompt.md) has the table.

Those routes also put all wavelengths on one Cherenkov cone. It opens at the mean
index of the light left after 40 m of water, because an OM sees the light that the
water let through. Against a cone for every wavelength the order 1 of an OM moves
by at most 0.64 % (`scripts/route_speed/shared_cone.py`).

## Groups of one OM

The tables depend on a pencil through $r$, $\theta$, its clock and the arrival
moments weighted with the acceptance $A(c) = a_0 + a_1 c + a_2 c^2 + a_3 c^3$.
Seen from one OM, pencils in the same cell of $\ln r$ (width
`merge_log_r` = 0.02), of the angle (relative width `merge_theta_ratio` = 0.08
above `merge_theta_min` = $2\times10^{-3}$ rad), of the arrival clock
$t_e + r/v$ (`merge_tau_ns` = 0.5 ns) and of the branch (the line of the pencil
enters the glass or misses it) are summed into one group. A group is read at
its mean geometry, carries the mean clock and a uniform clock window of width
$\sqrt{12\,\mathrm{var}(\tau)}$. A pencil with a large angular spread seen from the
OM is spread by a Gauss-Hermite rule before it joins the cells. The grouping error is of second
order in the cell widths.

Light that reaches the OM after the last time bin is needed in the charge alone.
Everything later than 10 ns (`LATE_MARGIN_NS`) after that bin therefore shares one
clock cell: the late secondaries of a muon of 10 TeV make 3.3 million groups
in place of 30 million, and no OM changes by more than $5\times10^{-5}$ pe.

```{figure} ../figures/order1/03-pencil-groups.png
:width: 80%

The 2,178 groups of one OM in the plane $(r, \theta)$ for the synthetic source
of the notebook. The size of a point is its light, the colour its clock. The clock grows with $r$ and the
light is spread over the angles.
```

`test_grouping_error_is_small_and_of_second_order_in_the_cell_widths` takes 3000
pencils in a blob of 0.15 m and 0.25 rad, an OM 3 m away, and scales all cells
by $s$ against single pencils. It requires the error of the charge and of the
1 ns bins (L1) to be below $10^{-3}$ at $s = 1$, more than 4 times larger at
$s = 2$ and more than 4 times smaller at $s = 0.5$.
`scripts/order1_accuracy.py` (section 3) measures at $s = 1$ the charge error
$-6.0\times10^{-4}$ and the bin error $6.2\times10^{-4}$.

## The glass tables

A group needs the order-1 light of a pencil that meets a real glass sphere,
with the direction of every photon at its entry. The tables hold it for a grid
of $r$ and $\theta$ as ten arrival moments of the entry direction (monomials
of the direction up to degree 3) with the time profile of each. See
{py:class}`~lighthit.receiver_first_atlas.FirstEntryAtlas`.

A pencil whose line enters the glass is on the hit branch, the others on the
miss branch, each with its own angular rows. The hit rows are uniform in
$\arcsin b$, with $b = (r/R)\sin\theta$ the impact parameter in glass radii.
The miss rows are uniform in $\theta - \alpha$ near the edge
$\alpha = \arcsin(R/r)$ and logarithmic beyond it, so that both branches crowd at
the edge, where the light changes fastest.

```{figure} ../figures/order1_tables/03-charge-table.png
:width: 75%

Order-1 charge per photon of the rows of the notebook atlas at three radii,
against the angle. The charge is flat while the line of the pencil enters the
glass, turns over at the edge angle $\alpha$ and falls by four orders of
magnitude to the back direction.
```

Every row is folded over the spectrum and stored at the times
$t_k = t_f + w\sinh u_k$, with $t_f = (r - R)/v$ the front and a scale $w$ that
grows with the angle, so the same nodes resolve the sharp rise near the glass
and the slow rise behind it. For a clock window of width $\Delta$ the table stores the time
integral $I_k$ of the profile, exact for a profile linear in $u$, so that the
mean over the window costs two reads. A group reads four corners of its cell,
bilinear in $\ln r$ and in the angular coordinate and linear in $u$.

{py:class}`~lighthit.receiver_first_adaptive.AdaptiveFirstEntry` reads most
groups from every $s$-th time node, bounds the error by the total variation of
the difference between the fine and the coarse profile and sends the groups
above the budget to the fine rows. The geometry tables
({py:class}`~lighthit.receiver_geometry.ReceiverGeometry`) hold the profile in
path length before the attenuation for a glass of radius 1, so one table serves
every water. {py:class}`~lighthit.receiver_first_spectral.SpectralFirstEntry` folds it in
closed form with the extinction of each band.

The checks, from `tests/test_order1_tables.py` and `tests/test_order1.py`:

* `test_interpolation_between_the_rows_is_within_the_stated_error`: a pencil
  halfway between two rows, at radii a factor $e^{0.05}$ apart, is read within
  $2\times10^{-3}$ of its charge on the hit branch and within $3\times10^{-3}$
  on the miss branch; the first miss cell next to the edge has the bound
  $2\times10^{-2}$ (angular interpolation).
* `test_interpolated_charge_and_bins_match_direct_glass_profiles`: charge and
  bins (L1) are within 3 % of profiles computed on the glass directly.
* `test_order1_of_a_small_glass_is_pi_r2_times_the_single_scattering_fluence`:
  for a glass of 1 cm at 2 m, the order 1 is $\pi R^2$ times the fluence of
  {py:mod}`lighthit.single` within 1 % in the charge and 2 % in the bins. At
  $\theta$ = 0.3, 1, 2.5 rad the charge differs by +0.46 %, +0.34 %, +0.14 %
  (`scripts/order1_accuracy.py`, section 1).
* `test_order1_of_a_pencil_aimed_at_the_glass_lies_between_the_straight_and_the_tangent_path`:
  all light of an aimed pencil arrives between $(r - R)/v$ and
  $\sqrt{r^2 - R^2}/v$, except a fraction below $10^{-4}$ (measured
  $6.4\times10^{-5}$, script section 2).

```{figure} ../figures/order1/04-time-profile.png
:width: 70%

Order-1 time profile at one OM from the pencil groups (solid) and from the
single pencils (dotted). The two coincide. The front rises at about 12 ns and
the tail falls by two orders of magnitude over the next 60 ns.
```

## Straight segments

A straight track ({py:class}`~lighthit.sources.CherenkovTrack`), and light
elements with `PromptConfig(element_method="segment")`, go through
{py:func}`~lighthit.receiver_segment.segment_order1`: point pencils are placed
on the segment and on its Cherenkov cone directly, and their profiles are read
from the geometry tables. Gauss-Legendre panels along the segment shrink
towards the point where the cone passes through the OM centre, and a panel edge
sits where the cone crosses the edge of the glass. Halving and doubling the constants of the grading changes the order 1 of
a 6 m segment by at most $4.2\times10^{-4}$ in the charge and
$1.3\times10^{-3}$ in the bins (`scripts/order1_accuracy.py`, section 5).
Light elements use the grouped algorithm of the previous sections by default.

`test_order1_of_a_point_element_is_the_ring_reference` runs both algorithms on a
point element of 2 cm at three OMs against the ring reference of
{py:mod}`lighthit.prompt_reference`. It requires the charge within 1.2 % and
the bins within 4 % (L1) for both.

## Orders 0 and 1 in physical time

{py:func}`~lighthit.prompt.transport_prompt` computes orders 0 and 1 at every
OM of the kernel in steps: the optics of the wavelength nodes, the source, the OMs in reach
(`max_distance_m`), order 0, order 1, the active OMs with their bins, and the
response.

Order 0 is the closed form of the cone root
({py:func}`~lighthit.prompt_order0.order0_charge`): the photon on the Cherenkov
cone that reaches the OM centre flies $d_* = d_\perp/\sin\theta_c$, with
$d_\perp$ the distance of the OM from the line of the element. For a track
element of length $L_e$ on a wavelength node,

$$
\Phi_0 = \frac{N_\lambda}{L_e}\,
         \frac{e^{-\mu_t d_*}}{2\pi\, d_\perp \sin\theta_c}\, A(\hat s\!\cdot\hat n),
$$

summed over the nodes with their weights and the OM area and efficiency.
`test_order0_of_a_track_is_the_closed_form` compares it with the same sum
written in numpy for OMs 2-14 m from a track of 40 m within a relative
$10^{-10}$. An OM whose cone root lies off the element gets no order 0
(`test_order0_is_zero_when_the_cone_root_lies_off_the_element`). The shower
route takes order 0 from chapter 6.

For a spectral cone order 1 is the sum over units of frozen cones, one per band
({py:func}`~lighthit.prompt_units.order1_of_cone`).

Most OMs of an event see too little light for the threshold $T$. A coarse order
1, $\tilde q_1$, from coarse pencils (`screen_cell_m` = 2 m,
`screen_pixel_face` = 8, `screen_ring_nodes` = 24) is computed at every OM, and
only the OMs with

$$
q_0 + q_e + m\,\max(\tilde q_1 + \epsilon, 0) \ge T
$$

get the fine pass. Here $q_e$ is the light of other orders that the caller counts
(`selection_extra_charge`), $m$ = `screen_margin` = 3 and $\epsilon$ =
`batch_charge_tolerance_pe`. The assumption is that an OM left at the screen has a ratio
$\tilde q_1/q_1$ no smaller than $\xi$, the smallest ratio of the fine OMs. If
$\xi < 1/m$ the selection is widened until no OM is added
({py:func}`~lighthit.receiver_prompt.check_screen`). On Geant4 electrons of 10
and 100 GeV in one cluster of Baikal-GVD,
`scripts/prompt_screen.py` gives $\xi$ = 0.92 and 0.88, and no OM above the
threshold is lost.

The result is a {py:class}`~lighthit.prompt_response.PromptTransportResponse`.
It keeps the orders apart (`charge_orders_pe`, `bins_orders_pe`) and lists the
computed ones in `computed_orders`. A request for order 2 or more raises
`OrderNotComputedError`, because a zero in its place would read as no light.
The light of order 2 and more comes from chapter 8.
