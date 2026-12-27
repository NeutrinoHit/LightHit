"""Wavelength-independent sphere geometry and analytic one-band folding."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import PchipInterpolator
from lighthit.receiver import SphereSurface
from lighthit.receiver_geometry import ReceiverGeometry,ReceiverGeometryConfig
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_fold import fold_first_entry,acceptance_moment_weights
from lighthit._receiver_geometry_fold import fold_coefficients


def test_exponential_polynomial_fold_and_positive_clock_ramps():
    paths=np.array([1.,1.2,2.,5.]);cdf=np.stack([paths,paths**2,paths**3],axis=-1)
    curve=PchipInterpolator(paths,cdf,axis=0);edges=np.arange(2.,26.,.3)
    for mu in [.0001,.2,10.]:
        for width in [0.,1e-7,.8,8.]:
            folded=fold_coefficients(path=paths,coeff=curve.c,extinction_per_m=mu,scattering_per_m=.02,
                speed_m_per_ns=.22,edges=edges,
                clock_width=width)
            charge=folded.charge
            value=folded.cdf
            density=lambda s:np.exp(-mu*s)*curve(s,1)*.02
            expected=quad_vec(density,paths[0],paths[-1],points=paths[1:-1],epsabs=1e-14,epsrel=1e-12)[0]
            np.testing.assert_allclose(charge,expected,rtol=2e-12,atol=1e-14)
            for i in [0,15,40,70]:
                lo=.22*(edges[i]-width/2);hi=.22*(edges[i]+width/2)
                weight=(lambda s:float(s<=hi)) if width==0 else (lambda s:np.clip((hi-s)/(.22*width),0.,1.))
                points=[s for s in [*paths[1:-1],lo,hi] if paths[0]<s<paths[-1]]
                ref=quad_vec(lambda s:density(s)*weight(s),paths[0],paths[-1],points=points,epsabs=1e-14)[0]
                np.testing.assert_allclose(value[i],ref,rtol=2e-10,atol=1e-14)


@pytest.fixture(scope='module')
def geometry():
    return ReceiverGeometry.build(radii_unit=np.array([14.,14.7,15.435]),g=.5,max_excess_unit=300.,
        config=ReceiverGeometryConfig(hit_nodes=17,miss_nodes=65,path_grid_nodes=513,path_nodes=256))


def test_geometry_fold_matches_direct_physical_paths_and_radius_scaling(geometry,tmp_path):
    R=.216;r=14.3*R;cap=np.arcsin(R/r);edges=np.arange(12.,60.,.5)
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.2,.1])
    for theta in [0.,.7*cap,1.02*cap,.6,2.5]:
        extent=np.nextafter(np.sqrt((r-R)*(r+R)),np.inf) if theta<=cap else R*(14.3+300.)
        direct=first_entry_profile(SphereSurface(R),distance_m=r,direction_cosine=np.cos(theta),g=.5,
            max_path_m=extent,path_nodes=256)
        ref=fold_first_entry(direct,extinction_per_m=[.1],scattering_per_m=[.02],speed_m_per_ns=[.22],
            spectral_weights=[[1.,0.]],time_edges_ns=edges)
        folded=geometry.fold(r,theta,SphereSurface(R),extinction_per_m=.1,
            scattering_per_m=.02,speed_m_per_ns=.22,time_edges_ns=edges)
        q=folded.charge
        f=folded.cdf
        tail=folded.tail_bound
        target=ref.charge[0]@angular
        assert abs(q@angular/target-1)<.03
        assert np.sum(abs(np.diff(f@angular)-np.diff(ref.cumulative[:,0]@angular)))/target<.03
        assert (tail==0)==(theta<=cap)
    geometry.save(tmp_path);loaded=ReceiverGeometry.load(tmp_path)
    before=geometry.profile(r,.4,SphereSurface(R))
    after=loaded.profile(r,.4,SphereSurface(R))
    np.testing.assert_array_equal(after.path_m,before.path_m)
    np.testing.assert_array_equal(after.cumulative_m_inv,before.cumulative_m_inv)
    # A geometrically similar receiver rescales paths by R and geometry by 1/R.
    larger=geometry.profile(2*r,.4,SphereSurface(2*R))
    np.testing.assert_array_equal(larger.path_m,2*before.path_m)
    np.testing.assert_array_equal(larger.cumulative_m_inv,before.cumulative_m_inv/2)


def test_parallel_geometry_uses_one_path_coordinate_for_all_blocks(tmp_path):
    cfg=ReceiverGeometryConfig(hit_nodes=3,miss_nodes=3,path_grid_nodes=17,path_nodes=16,path_order=4,scatter_order=8)
    options=dict(radii_unit=np.array([2.,2.1,2.2,2.3]),g=.5,max_excess_unit=20.,config=cfg)
    direct=ReceiverGeometry.build(**options)
    parallel=ReceiverGeometry.build_parallel(**options,output=tmp_path,jobs=2)
    for name in ('hit_cdf','hit_total','hit_entry','miss_cdf','miss_total'):
        np.testing.assert_array_equal(getattr(parallel,name),getattr(direct,name))


def test_compiled_scalar_pchip_matches_nonuniform_flat_and_turning_panels():
    from lighthit._receiver_geometry_lookup import pchip_coefficients
    path=np.array([1.,1.01,1.7,2.,5.,8.])
    for y in [np.array([0.,.3,.3,.35,.8,1.]),np.array([0.,.3,-.1,.35,.8,.6])]:
        actual=pchip_coefficients(path,y)[:,:,0]
        np.testing.assert_allclose(actual,PchipInterpolator(path,y).c,rtol=1e-12,atol=1e-12)


def test_compiled_partial_spectrum_matches_readable_moment_folds(geometry):
    R=.216;r=np.array([14.1,14.3,15.])*R
    angle=np.array([.01,.2,2.]);clock=np.array([.1,-.2,.3]);spread=np.array([0.,.8,.4])
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.2,.1])
    moments=np.stack([np.array([[w],[-w]])*angular for w in [1.,.4,.2]])
    t=dict(mut=np.array([.1]),mus=np.array([.02]),speed=np.array([.22]),s0w=np.array([1.]),s2w=np.array([.5]))
    edges=np.arange(10.,70.,.5);q0=0.;f0=np.zeros(len(edges))
    for ri,ai,ci,wi,mi in zip(r,angle,clock,spread,moments):
        folded=geometry.fold(ri,ai,SphereSurface(R),extinction_per_m=.1,scattering_per_m=.02,
            speed_m_per_ns=.22,time_edges_ns=edges-ci,clock_width_ns=wi)
        coef=mi[0]+.5*mi[1]
        q0+=folded.charge@coef
        f0+=folded.cdf@coef
    response=geometry.sum_groups(r,angle,clock,spread,moments,edges,surface=SphereSurface(R),tables=t)
    q=response.charge
    b=response.bins
    bound=response.tail_bound
    assert abs(q/q0-1)<.001
    assert np.sum(abs(b-np.diff(f0)))/q0<.003
    assert bound>=0
    assert b.min()>-1e-13


def test_orientation_linear_panels_match_refined_moment_folds(geometry):
    from lighthit._receiver_geometry_lookup import sum_linear_pencils
    r=14.3*.216;theta=.2;edges=np.arange(10.,70.,.5)
    looks=np.array([[0.,0.,1.],[.3,.4,np.sqrt(.75)],[.8,.6,0.]])
    poly=np.array([1.,.2,.1,.03]);R=.216
    response=sum_linear_pencils(offsets=np.array([0,1]),radii=np.array([r]),angles=np.array([theta]),clocks=np.array([.1]),
        source_weight=np.array([1.]),direction=np.array([[0.,0.,1.]]),basis_x=np.array([[1.,0.,0.]]),
        looks=looks,polynomial=poly,edges=edges,R=R,g=geometry.g,log_radii=np.log(geometry.radii_unit*R),
        maximum=geometry.path_u_max,max_excess=geometry.max_excess_unit,hit_cdf=geometry.hit_cdf,
        hit_total=geometry.hit_total,miss_cdf=geometry.miss_cdf,miss_total=geometry.miss_total,
        extinction_per_m=np.array([.1]),scattering_per_m=np.array([.02]),speed_m_per_ns=np.array([.22]))
    q=response.charge[0]
    b=response.bins[0]
    reference=geometry.fold(r,theta,SphereSurface(R),extinction_per_m=.1,scattering_per_m=.02,
        speed_m_per_ns=.22,time_edges_ns=edges-.1)
    refq=reference.charge
    reff=reference.cdf
    for j,look in enumerate(looks):
        weight=acceptance_moment_weights(look,poly);expected=refq@weight
        assert abs(q[j]/expected-1)<.003
        assert abs(b[j]-np.diff(reff@weight)).sum()/expected<.005
        assert b[j].min()>-1e-14


def test_segment_cone_quadrature_preserves_mass_at_glass_grazing():
    from lighthit._receiver_segment_numba import Segment, SegmentQuadrature, segment_pencils
    axis=np.array([0.,0.,1.]);receiver=np.array([3.2,0.,0.]);cone=1/1.35
    root=3.2*cone/np.sqrt(1-cone*cone)
    ax,aw=np.polynomial.legendre.leggauss(3);gx,gw=np.polynomial.legendre.leggauss(4)
    segment=Segment(start=np.array([0.,0.,-root-.5]),axis=axis,length=1.,density=1.,cone=cone,t0=0.,dtda=3.4)
    quadrature=SegmentQuadrature(front_width=2.5,grade_ratio=.3,grade_min=1e-4,max_relative=.5,phi_panel=1.,
        phi_uniform=16,max_breaks=20000,ax=ax,aw=aw,gx=gx,gw=gw)
    rays=segment_pencils(receiver=receiver,origin=0.,R=.216,speed=.22,segment=segment,quadrature=quadrature)
    assert np.sum(rays.weights)==pytest.approx(1.,rel=3e-8)
    np.testing.assert_allclose(np.linalg.norm(rays.directions,axis=1),1.,atol=1e-14)
    hit=rays.angles<np.arcsin(.216/rays.radii)
    assert hit.any() and (~hit).any()


# ---------------------------------------------------------------------------
# Steps of the readable and the compiled reading of the geometry
# ---------------------------------------------------------------------------

def test_end_slope_is_zero_against_the_secant_and_limited_to_three_secants():
    from lighthit._receiver_geometry_lookup import end_slope
    # equal panels, secants 1 and 1: the three-point value (3 * 1 - 1 * 1) / 2 = 1
    assert end_slope(h_near=1., h_far=1., delta_near=1., delta_far=1.) == 1.
    # the three-point value (3 - 10) / 2 < 0 points against the secant 1
    assert end_slope(h_near=1., h_far=1., delta_near=1., delta_far=10.) == 0.
    # secants change sign and (3 + 10) / 2 = 6.5 exceeds 3 * 1
    assert end_slope(h_near=1., h_far=1., delta_near=1., delta_far=-10.) == 3.


def test_look_weights_equal_the_acceptance_averaged_over_the_pencil_azimuth():
    """Points in pairs d_y = +-sqrt(1 - d_x^2 - d_z^2): the odd powers of d_y cancel exactly."""
    from lighthit._receiver_geometry_lookup import look_weights
    from lighthit.receiver_first import MOMENT_POWERS
    rng = np.random.default_rng(7)
    look = rng.normal(size=3)
    look /= np.linalg.norm(look)
    basis_x = np.array([1., 0., 0.])
    direction = np.array([0., 0., 1.])
    # the look in the frame of the pencil: x = look . basis_x, z = look . direction
    polynomial = np.array([.7, -.3, .5, .2])
    weights = look_weights(look=look, basis_x=basis_x, direction=direction, polynomial=polynomial, weight=1.5)
    for d_x, d_z in [(.3, .5), (-.6, .2), (.1, -.8)]:
        d_y = np.sqrt(1 - d_x ** 2 - d_z ** 2)
        eta = [look @ np.array([d_x, sign * d_y, d_z]) for sign in (1, -1)]
        acceptance = 1.5 * np.mean([np.polynomial.polynomial.polyval(e, polynomial) for e in eta])
        monomials = [d_x ** i * d_z ** j for i, j in MOMENT_POWERS]
        assert weights @ np.array(monomials) == pytest.approx(acceptance, rel=1e-13)


def test_numpy_and_compiled_tail_bounds_agree_and_a_hit_has_none():
    from lighthit._receiver_geometry_lookup import unit_tail_bound
    from lighthit.receiver_geometry import tail_bound
    R, g = .216, .7
    miss = tail_bound(r_m=3., theta=1., R=R, g=g, scattering_per_m=.02, extinction_per_m=.1, path_end_m=40.)
    compiled = unit_tail_bound(weight=1., g=g, R=R, scattering_per_m=.02, extinction_per_m=.1, path_end_m=40.)
    assert miss == pytest.approx(compiled, rel=1e-14)
    # the bound is mu_s 2 pi p_max exp(-mu_t R S_end) / R with p_max = (1 + g) / (4 pi (1 - g)^2)
    p_max = (1 + g) / (4 * np.pi * (1 - g) ** 2)
    assert miss == pytest.approx(.02 * 2 * np.pi * p_max * np.exp(-.1 * 40.) / R, rel=1e-14)
    assert tail_bound(r_m=3., theta=.01, R=R, g=g, scattering_per_m=.02, extinction_per_m=.1, path_end_m=40.) == 0.


def test_entry_path_from_the_angle_and_from_the_cosine_agree_and_solve_the_sphere_equation():
    from lighthit.receiver_geometry import entry_path, row_entry_path
    rho, theta = 5., .1
    entry = entry_path(rho, theta)
    assert row_entry_path(rho, np.cos(theta)) == pytest.approx(entry, rel=1e-13)
    # the point at the path S_e is on the unit sphere: |rho e_z - S_e d|^2 = 1
    point = np.array([-entry * np.sin(theta), 0., rho - entry * np.cos(theta)])
    assert np.linalg.norm(point) == pytest.approx(1., rel=1e-12)


def test_path_end_is_the_tangent_for_a_hit_and_rho_plus_excess_for_a_miss():
    from lighthit.receiver_geometry import path_end
    assert path_end(5., True, 50.) == pytest.approx(np.sqrt(24.))
    assert path_end(5., False, 50.) == 55.


def test_coincident_nodes_keep_the_last_value_and_the_first_node_its_own():
    from lighthit._receiver_geometry_lookup import merge_coincident_nodes as compiled_merge
    from lighthit.receiver_geometry import GeometryProfile, merge_coincident_nodes
    path = np.array([0., 0., 1., 1., 1., 2.])
    values = np.array([1., 2., 3., 4., 5., 6.])
    merged = merge_coincident_nodes(GeometryProfile(path_m=path, cumulative_m_inv=values[:, None]))
    kept = compiled_merge(path.copy(), values.copy(), len(path))
    expected_path = [0., 1., 2.]
    expected_values = [1., 5., 6.]   # the first node keeps 1, not 2
    assert merged.path_m.tolist() == expected_path
    assert merged.cumulative_m_inv[:, 0].tolist() == expected_values
    assert kept == 3


def test_a_pencil_outside_the_radial_rows_is_refused(geometry):
    R = .216
    angle, clock, spread = np.array([.3]), np.array([0.]), np.array([0.])
    moments = np.zeros((1, 2, 10))
    tables = dict(mut=np.array([.1]), mus=np.array([.02]), speed=np.array([.22]), s0w=np.array([1.]),
                  s2w=np.array([0.]))
    for r in (.9 * R, 100 * R):
        with pytest.raises(ValueError, match='outside receiver geometry atlas'):
            geometry.sum_groups(np.array([r]), angle, clock, spread, moments, surface=SphereSurface(R), tables=tables)
        with pytest.raises(ValueError, match='outside unit-sphere atlas'):
            geometry.profile(r, .3, SphereSurface(R))


def test_toy_geometry_without_attenuation_gives_the_total_of_the_last_row():
    """Rows 0 below the end and 1 at the end: the charge is mu_s c_0 / (rho R)."""
    from lighthit._receiver_geometry_lookup import sum_geometry_groups
    moments = np.zeros((1, 2, 10))
    moments[0, 0, 0] = 3.
    result = sum_geometry_groups(radii=np.array([11.]), angles=np.array([2.]), clocks=np.zeros(1),
        spreads=np.zeros(1), moments=moments, edges=np.zeros(0), R=1., g=0.,
        log_radii=np.log(np.array([10., 12.])), maximum=float(np.arcsinh(62.)), max_excess=50.,
        hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)), hit_entry=np.zeros((2, 3, 10)),
        miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)), extinction_per_m=np.zeros(1),
        scattering_per_m=np.array([.02]), speed_m_per_ns=np.array([.22]), weight_field0=np.ones(1),
        weight_field2=np.zeros(1))
    assert result.charge == pytest.approx(.02 * 3. / 11., rel=1e-12)
    assert result.tail_bound == pytest.approx(3. * .02 / 2., rel=1e-12)


def test_geometry_rejects_each_invalid_input_with_its_own_message():
    config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    options = dict(radii_unit=np.array([10., 12.]), g=.5, max_excess_unit=50., config=config)
    with pytest.raises(ValueError, match='radii'):
        ReceiverGeometry.build(**dict(options, radii_unit=np.array([.5, 12.])))
    with pytest.raises(ValueError, match='asymmetry'):
        ReceiverGeometry.build(**dict(options, g=1.))
    with pytest.raises(ValueError, match='excess'):
        ReceiverGeometry.build(**dict(options, max_excess_unit=0.))
    with pytest.raises(ValueError, match='too short'):
        ReceiverGeometry.build(**options, path_u_max=1.)


def test_tangent_pencil_ends_where_the_hit_and_miss_branches_meet():
    from lighthit.receiver_geometry import entry_path, path_end
    rho = 3.
    theta = np.arcsin(1 / rho)
    assert entry_path(rho, theta) == pytest.approx(np.sqrt(rho ** 2 - 1), rel=1e-7)
    assert path_end(rho, True, 50.) == pytest.approx(np.sqrt(rho ** 2 - 1), rel=1e-15)


def test_hit_path_end_goes_to_zero_as_rho_goes_to_one():
    from lighthit.receiver_geometry import path_end
    assert path_end(1. + 1e-12, True, 50.) == pytest.approx(0., abs=1e-5)


def test_tail_bound_of_a_pencil_without_scattering_is_zero_and_of_isotropic_light_is_half_of_the_exponential():
    from lighthit.receiver_geometry import tail_bound
    kwargs = dict(r_m=10., theta=1., R=1., path_end_m=10., extinction_per_m=.1)
    assert tail_bound(g=.5, scattering_per_m=0., **kwargs) == 0.
    assert tail_bound(g=0., scattering_per_m=.1, **kwargs) == pytest.approx(.05 * np.exp(-1.), rel=1e-15)


@pytest.mark.parametrize("count", [1, 2])
def test_receiver_linear_pencils_keep_order_across_threads(geometry, count):
    """Segments of unequal length, one of them empty, give the same bits for one and several looks."""
    import numba
    from lighthit._receiver_geometry_lookup import sum_linear_pencils, sum_linear_pencils_in_turn
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("Two threads are required")
    n = 1031
    radius = 0.2
    args = dict(offsets=np.array([0, 7, 7, 600, n]), radii=np.linspace(14.1, 15., n) * radius, angles=np.linspace(.01, .7, n),
                clocks=np.linspace(0., 2., n), source_weight=np.arange(1., n + 1.) / n,
                direction=np.tile([0., 0., 1.], (n, 1)), basis_x=np.tile([1., 0., 0.], (n, 1)),
                looks=np.array([[0., 0., 1.], [.8, .6, 0.]])[:count], polynomial=np.array([1., .2, .1, .03]),
                edges=np.arange(10., 60.), R=radius, g=geometry.g, log_radii=np.log(geometry.radii_unit * radius),
                maximum=geometry.path_u_max, max_excess=geometry.max_excess_unit, hit_cdf=geometry.hit_cdf,
                hit_total=geometry.hit_total, miss_cdf=geometry.miss_cdf, miss_total=geometry.miss_total,
                extinction_per_m=np.full(4, .1), scattering_per_m=np.full(4, .02),
                speed_m_per_ns=np.full(4, .22))
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        reference = sum_linear_pencils(**args)
        numba.set_num_threads(2)
        actual = sum_linear_pencils(**args)
        for same in (actual, sum_linear_pencils_in_turn(**args)):
            np.testing.assert_array_equal(same.charge, reference.charge)
            np.testing.assert_array_equal(same.bins, reference.bins)
        assert not actual.charge[1].any() and np.all(actual.charge[[0, 2, 3]] > 0)
    finally:
        numba.set_num_threads(previous)
