# The muon route

A muon crossing the detector leaves a track of hundreds of metres and, along it,
thousands of secondary particles. The muon route computes the response of every
OM to all of them. It adds the five parts of the response: order 0 of all
charged steps (chapter 6), and orders 1 and $\ge 2$ of the primary muon and of
its secondaries. The code is {py:mod}`lighthit.muon`; the entry point is
{py:class}`~lighthit.muon.api.MuonTransport`, and the notebook
[The muon route](../../notebooks/muon_route.ipynb) runs a 300 GeV muon through
it. Four notebooks run each part alone:
[primary](../../notebooks/muon_primary.ipynb),
[orders $\ge 2$ and $\beta<1$](../../notebooks/muon_ge2.ipynb),
[secondaries](../../notebooks/muon_secondaries.ipynb) and
[preview](../../notebooks/muon_preview.ipynb).

## The event and its parts

The input is the list of all charged steps of the event and, for each step, its
family: the primary muon, or the first-generation secondary it descends from
({py:func}`~lighthit.streamed.particle_ancestry` builds the table from the
Geant4 particles). One call to
{py:func}`~lighthit.muon.api.transport_muon` does the following.

1. The time origin of each OM is the earliest arrival of any step at the
   fastest group speed; primary and secondaries share it.
2. Order 0 of every OM comes from the direct ring of chapter 6.
3. The preview estimates orders 1 and $\ge 2$ at every OM and selects the OMs
   for the full solve.
4. On the selected OMs the primary and the secondary packets give orders 1
   and $\ge 2$.
5. The parts are added by order on the clock of each OM.

OMs that are not selected keep order 0 and the preview estimate of the
scattered charge. Such an OM is never marked active: an estimate does not
switch an OM on.

## The primary as a polyline

Geant4 gives the primary as thousands of short steps. The tables of the route
(chapters 5, 7 and 8) answer for a straight piece, so the track is cut into
chords ({py:func}`~lighthit.muon.primary_polyline.fit_primary_polyline`). The
steps are split recursively at the middle of their path until the chord from the
start of the first step to the end of the last fits them within
{py:class}`~lighthit.muon.primary_polyline.PrimaryPolylineConfig`:

$$
\delta_x \le 1\ \text{cm}, \quad \delta_t \le 0.01\ \text{ns}, \quad
\delta_u \le 3\ \text{mrad}, \quad \delta_\beta \le 2\times10^{-4},
$$

with the chord at most 250 m. Here $\delta_x$ is the largest distance of a
step end from the chord, $\delta_t$ the largest departure from the linear
clock of the chord, $\delta_u$ the light-weighted rms angle between the
directions of the steps and the chord, and $\delta_\beta$ the spread of the
velocity. A piece keeps the sums $C_0 = \sum c_{0,i}$ and
$C_2 = \sum c_{2,i}$ of its steps, so its spectrum
$(C_0 + C_2/n^2)/\lambda^2$ equals theirs at every wavelength, and its
velocity is $\beta_{\rm eff} = \sqrt{-C_0/C_2}$. The tolerances fix the
geometry and do not bound the signal, which depends on the distance of the OM.
The notebook measures it: the 4289 steps of a 200 GeV muon over 110 m become 3
pieces with a largest position error of 5.71 mm, and order 1 of the pieces
differs from that of the steps by at most $3.87\times10^{-3}$ at 16 OMs between
5 m and 40 m.

```{figure} ../figures/muon_primary/01-polyline-over-track.png
:width: 80%

Transverse offsets of the 4289 steps of the 200 GeV muon from the line joining
its ends (dots, two axes) and the three pieces (lines). The track bends by
about 2.5 cm over 110 m, so three chords hold it.
```

## Primary: order 1 and orders $\ge 2$ from atlases

For an OM at distance $\rho$ from the line of a piece, a point of the piece at
distance $u$ before the closest point emits a cone whose light reaches the OM.
Let $S(u)$ be the integral of this response along the track from a fixed
origin. The response of a piece is $S(u_s) - S(u_e)$ at its two ends, times its
light density $c_0' = C_0/L$. The primitives are stored once per medium and OM,
in the frame of the piece, as an atlas:

* **Order 1**: {py:class}`~lighthit.muon.track_first_atlas.TrackFirstAtlasStore`.
  A row fixes $\rho$, the look of the OM and the clock speed. With a cubic
  acceptance in the arrival cosine, the response is a cubic polynomial of the
  look with ten monomials $n_x^i n_z^j$, $i+j \le 3$, and the rows of ten looks
  give its coefficients exactly.
* **Orders $\ge 2$**: {py:class}`~lighthit.muon.track_ge2_atlas.DiskTrackGe2Atlas`
  holds the same ten rows for the response of the tables of chapter 5, between a
  smallest and a largest radius of the tables. The test
  `test_ten_looks_reproduce_any_cubic_of_the_look` shows that the look matrix
  has condition number 26.96 and reproduces a cubic exactly.

Between radius nodes the rows are interpolated; this is the approximation. The
order $\ge 2$ atlas reproduces the direct integral along 40 m of track within
1 % in charge (`test_piece_inside_atlas_agrees_with_direct_charge`; the bound is
the charge target of the builder). The part of a piece closer to an OM than the
smallest radius of the tables is left to the near-field clamp (chapter 12).

The atlases are built for $\beta = 1$. Let $\delta = 1/\beta - 1$. For a piece
with $\beta_{\rm eff} < 1$ the order $\ge 2$ charge is the parabola through the
exact cones at $\delta = 0$, $\delta_{\max}/2$ and $\delta_{\max}$,

$$
q(\beta) = q_0 + \delta\, q_1 + \delta^2 q_2 ,
$$

with the modes $q_1$, $q_2$ tabulated on the panels of the atlas
({py:mod}`lighthit.muon.ge2_charge_beta_atlas`). Order 1 uses the exact yield
ratio times one fitted mode ({py:mod}`lighthit.muon.first_charge_beta_atlas`).

```{figure} ../figures/muon_ge2/03-beta-modes-against-direct.png
:width: 70%

Order $\ge 2$ charge of a piece against $\beta$, relative to $\beta = 1$: the
direct integral with the exact cone (line) and the two modes (circles). Down to
$\beta_{\min} = 0.99$ the modes follow the line; the notebook prints the largest
relative difference for $\beta$ from 0.99 to 1 at $\rho = 9$ m: $3.12\times10^{-9}$.
```

Where an atlas does not apply, the route integrates the piece directly. For
order 1 the muon is then a luminous line whose photons leave at the Cherenkov
angle, and the integral over this line needs no tables
({py:mod}`lighthit.muon.cone_line`); closer than 0.5 m to an OM, where the glass is
not small, and for slower pieces, whose Cherenkov angle differs by more than
0.01 rad, it follows the rays through the glass.

```{figure} ../figures/muon_primary_transport/03-cone-nodes.png
:width: 70%

Where along the track the cone line collects order 1 of an OM, in units of the
distance $\rho_\perp$ to the track, without extinction. The peak is the point whose
photons fly straight at the OM; the scattered light comes from its surroundings.
```

Order 1 drops the intervals that cannot matter: upper bounds of their charge
({py:mod}`lighthit.muon.track_first_bounds`) are sorted, and the longest prefix
whose sum stays within `tail_pe` = $10^{-6}$ pe per OM is dropped. The dropped
light is at most the sum of the bounds
(`test_omitted_prefix_bounds_the_measured_tail`). The driver is
{py:func}`~lighthit.muon.universal_primary.transport_universal_primary`.

## Secondaries as packets

Most steps of a muon event are secondaries: in the 200 GeV, 110 m muon of the
notebook, 18625 of 22914 steps belong to 3872 families. Secondary light is
computed per group of steps, a *packet*, compact in space and time.
{py:func}`~lighthit.muon.muon_packets.partition_muon`
forms the packets from the ancestry; every step falls in exactly one:

* the steps of the primary form packet `primary`;
* emission more than 10 ns after the light cone of its root goes into packets
  of 20 ns;
* $e^\pm$ and $\gamma$ above 0.1 GeV form one shower packet per family;
* softer electromagnetic steps go into cells of 5 m along the axis and 20 ns;
* other particles are kept separately.

With the defaults of {py:class}`~lighthit.muon.muon_packets.PacketConfig` the
notebook muon gives 42 packets: the primary, 19 shower packets and 22 soft
packets.

```{figure} ../figures/muon_secondaries/01-packets-along-track.png
:width: 80%

The 22914 steps of the muon against $z$ along the track and distance $\rho$
from it. Red: the 19 shower packets. Blue: the soft electrons, 22 packets. Black: the
primary.
```

The order-1 light of a packet is a grouped solution of chapter 7 on the OMs
that the support sphere of the packet can reach
({py:mod}`lighthit.muon.secondary_first`). One call for all secondaries of a long
muon would need too much scratch memory, so the solve is split. With
{py:func}`~lighthit.muon.api.route_config` (`first_source='axial'`) a shower or
hadronic packet whose root has at least `first_axial_family_GeV` = 1 GeV keeps
its own call, and other secondary steps join pieces of `first_axial_m` =
100 m along the muon. The prompt electromagnetic families below `first_halo_GeV` =
1 GeV are the halo of delta electrons. From an OM they look like a uniform glow around
the track, so the route computes their order 1 together, as one luminous line with
the light and the angular distribution of the steps
({py:mod}`lighthit.muon.halo_line`). The line forgets the azimuth of every electron and
uses one angular distribution for the whole track. At one OM each costs about ten per
cent of order 1 of the halo, a small part of the charge. On four muons of 100 GeV
and 1 TeV in the synthetic array of 288 OMs the line changes the charge of an OM above
0.1 pe by 0.3 to 0.4 % (median of the OMs) and by at most 1.6 %.

```{figure} ../figures/muon_secondaries/06-halo-against-steps.png
:width: 70%

Order 1 of the halo of the notebook muon on rings of 12 OMs, over the mean of the
ring. Circles: every step. Crosses: the line of the route. Diamonds: the line in
cells of 2 m, each with its own angular distribution; they return to the mean.
```

The error budgets of the parts add to at most the
tolerance of $10^{-6}$ pe (`test_budgets_of_the_parts_add_to_at_most_epsilon`).

Order $\ge 2$ of a packet becomes sparse source cells
({py:mod}`lighthit.muon.joint_source`) applied to the transport kernel of
chapter 5 in batches. At each OM, packets whose centroid prediction
$\widehat Q_{pd}$ is small are omitted, with safety factor $s$ and fraction
$\epsilon$ (`ge2_skip_epsilon`):

$$
s \sum_{p\ \rm omitted} |\widehat Q_{pd}| \;\le\; \epsilon \Big|\sum_p \widehat Q_{pd}\Big| .
$$

Pairs near the source or across a radial boundary of the tables stay in.

## Preview and selection of OMs

The full solve of an OM is costly, and few OMs reach the threshold of a muon.
The route first estimates the scattered charge of every OM
({py:func}`~lighthit.muon.preview.independent_preview`); the estimate is not a
bound.

The steps are grouped ({py:func}`~lighthit.muon.preview.group_elements`) by
cells of `CELL_M` = 4 m, direction and $\beta$ class, and by being primary or
not. A group has the light-weighted position $\mathbf x_g$ and axis
$\hat u_g$, and the velocity

$$
\beta_g = \sqrt{-\sum C_0 \Big/ \sum C_2},
$$

so that its light $\sum C_0 + \sum C_2/n^2$ equals that of its members at every
index $n$. Each group is looked up, at its distance $\rho$ and axial position $z$ from
each OM, in a Monte Carlo atlas $D_o(\beta,\rho,z)$ of the positive
fluence of order $o = 1, \ge 2$, with its sampling spread $\sigma_o$
({py:mod}`lighthit.muon.positive_fluence`). With $A_{\max}$ the largest value of the acceptance (the estimate does not
depend on the OM orientation) and $S_j$ the effective area of OM $j$, the
preview charge is
$Q_{j,o} = S_j A_{\max} \sum_g C_{0,g} D_o$.

```{figure} ../figures/muon_preview/03-fluence-map.png
:width: 90%

The atlas of order 1 at $\beta = 1$ for a point on the axis at the origin.
Left: fluence $\Phi_1$ per $C_0$ against axial position $z$ and distance
$\rho$; the ridge is the Cherenkov cone. Right: the relative sampling spread,
small near the ridge and large in the sparse region far from the source.
```

`test_point_source_preview_against_the_rte` compares the preview of a point
emitter with the point Green function of chapter 4. Off the Cherenkov ridge it
agrees within 4.0 times its own spread (16 comparisons, false-alarm probability
$10^{-3}$); the test records a measured maximum of 1.8 sigma. On the ridge the
cell value is below the point value, and the spread does not contain the
difference.

{py:func}`~lighthit.muon.adaptive_screen.adaptive_candidates` then chooses the
OMs. With $Q^{(0)}_j$ the order-0 charge plus the light of other sources and
$P_j$ the preview charge of orders $\ge 2$ and 1, an OM is solved when

$$
Q^{(0)}_j + m\,P_j \ge T ,
$$

with $T$ the threshold and $m$ = `scatter_margin` = 2 for `MuonTransport`. Two
more rules add OMs. The OM with the largest $Q^{(0)} + P$ on every string is
solved. An OM is forced when a group may come closer than the smallest radius
$r_{\min}$ of the order $\ge 2$ tables, since a group is no point source there,
or when its spread exceeds `UNCERTAIN_FRACTION` = 0.25 of its charge and the
estimate can reach `REACH_FRACTION` = 1/8 of $T$
({py:func}`~lighthit.muon.preview.forced_oms`). After each round, a solved OM
that the score missed opens its whole cluster, and $m$ grows to the largest
observed ratio of solved to preview charge. The rounds stop when none adds an
OM. OMs left out are not certified dark: they keep the preview charge, with the
real orientation of the OM
({py:mod}`lighthit.muon.angular_preview`).

## Limits

* The atlases belong to one medium and one OM response; a kernel is accepted
  when its optical contract agrees with the stored one
  ({py:mod}`lighthit.muon.optics_contract`).
* A primary line through the centre of an OM raises an error; the event route
  of chapter 11 then runs that source through the shower route.
* The preview is an estimate. The margin $m$ and the rounds guard against its
  misses and do not remove them.
