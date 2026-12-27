"""
    TnwApprox

Approximate capillary-thinning trajectories of the single-mode C2D2 (and FENE-P) dumbbell, the
normalizers built from them, and the extraction of h*_K from a measured elastic point.

This is the code behind the approximate solutions and the normalizers of the Thin-n-Win paper. It is a
Julia port of the Python scripts used while writing the paper; `test_approx.jl` checks it against numbers
written by those scripts.

Model and notation (all dimensionless, as in the paper)
-------------------------------------------------------
* Uniaxial dumbbell (UD): the radial conformation is held at equilibrium, M_rr = 1/3, and the axial
  component is carried as m = 3 M_zz (m = 1 at rest). Trace E2 = (m + 2)/3, stretch M = E2.
* FENE-P factor f = (N_K - 1)/(N_K - E2); polymer stress S(m) = f m - 1 (units n k_B T),
  free energy ΔA = (3(N_K - 1)/2) ln f - (1/2) ln m, polymer tension T_p = S - ΔA.
* Drag ratio ν(E2) = ζ(E)/ζ(1) from the kernel's `Drag.drag_ratio_zimm` (E = √E2), so the C2D2
  schemes are exactly those of C2D2.jl. U1 = U_Z ζ(1)/ζ_Z, with U_Z the dilute value of
  λ1 k_BT/(η_s R_eo^3) for the relaxation time of the conformation
  tensor (0.325/2 in the non-draining limit; table data/U1_dilute.csv, cubic in ln(h*_K √N_K) between table points).
* Stress concentration K = U1 φ/C_φ (the drag sees φ, the stress sees φ/C_φ); C_φ defaults to 0.5.
* Viscocapillary constant H_v = (2X_v - 1)/3 with X_v = 0.7127.
* Closures for the end-plate factor X (paper Eq. Xclosure): `:cap` (Semenov energy cap ψ*(M) = S/T_p,
  the paper's default), `:lin2` (fixed cap ψ* = 2, X_e = 3/2), `:lin1` (ψ* = 1, X_e = 1), and the constant
  closures `:xv` (X = X_v throughout) and `:xe` (X = 3/2 throughout).

Main entry points
-----------------
    m  = UDModel(NK, hK, phi; model=:oescui, Cphi=0.5)
    n  = normalizers(m; closure=:cap)            # Wi_e-bar, De-bar (corner onset De), De0-bar, Ca_e-bar, ...
    tr = plateau_trajectory(m)                    # approximate trajectory in the zero-De0 limit
    tc = corner_trajectory(m)                     # approximate trajectory at the predicted corner
    F  = master_curve(x; closure=:cap, model=:oescui)            # Ca_e/Ca_e,c = f(x)/(1.5 x)
    r  = extract_hsk(NK, phi, Wi_e, De_on; closure=:cap)          # h*_K from one measured elastic point
"""
module TnwApprox

const KERNEL = normpath(joinpath(@__DIR__, "..", "..", "..", "models", "kernel", "Drag.jl"))
include(KERNEL)
using .Drag: drag_ratio_zimm, DEFAULT_C_PHI
using LinearAlgebra: \

export UDModel, normalizers, predict_run, theta_on_pred, plateau_trajectory, corner_trajectory, master_curve, master_params,
       extract_hsk, psistar, Wi_ss, Wi_ec, sc_point, U1_dilute, HV, XV

# ─────────────────────────────── constants ───────────────────────────────
const XV = 0.7127                      # viscocapillary end-plate factor (Papageorgiou 1995)
const HV = (2XV - 1)/3                 # 0.1418
const WICS = 0.5
const KP = 0.76                        # plateau rule: onset Wi = KP × Wi on the zero-De0 VC curve
const TH_MAX = 0.34                    # validity: predicted onset stretch M_on/N_K ≤ 0.34
# calculator constants (affine onset law C_o, snapback A_s): cap closure and linear closure
const CO_CAP, AS_CAP = 0.55, 4.3
const CO_LIN, AS_LIN = 0.55, 5.0
const DATA = joinpath(@__DIR__, "data")

# ─────────────────────────────── small numerics ───────────────────────────────
"""Root of f on [a, b] by bisection (f(a), f(b) of opposite sign); `nothing` if no bracket."""
function bisect(f, a, b; tol=1e-13, maxit=200)
    fa, fb = f(a), f(b)
    (isfinite(fa) && isfinite(fb)) || return nothing
    fa == 0 && return a; fb == 0 && return b
    sign(fa) == sign(fb) && return nothing
    for _ in 1:maxit
        c = (a + b)/2; fc = f(c)
        (fc == 0 || (b - a)/2 < tol*max(1.0, abs(c))) && return c
        if sign(fc) == sign(fa); a, fa = c, fc; else; b, fb = c, fc; end
    end
    return (a + b)/2
end
"""Linear interpolation of y(x) at xi (x ascending), clamped at the ends."""
function interp1(x::AbstractVector, y::AbstractVector, xi::Real)
    xi <= x[1] && return y[1]
    xi >= x[end] && return y[end]
    j = searchsortedlast(x, xi); t = (xi - x[j])/(x[j+1] - x[j]); return y[j] + t*(y[j+1] - y[j])
end
logspace(a, b, n) = exp.(range(log(a), log(b); length=n))

# ─────────────────────────────── U1 at infinite dilution ───────────────────────────────
const _UTAB = let
    rows = [split(l, ',') for l in readlines(joinpath(DATA, "U1_dilute.csv"))[2:end] if !isempty(strip(l))]
    [(parse(Float64, r[1]), parse(Float64, r[2]), parse(Float64, r[3])) for r in rows]
end
const _UFIT = let   # least-squares cubic of U_Z in z = ln(h*_K √N_K)
    z = [log(h*sqrt(N)) for (N, h, _) in _UTAB]; u = [U for (_, _, U) in _UTAB]
    A = hcat(z.^3, z.^2, z, ones(length(z))); A \ u
end
"""
    U1_dilute(NK, hK) -> U_Z

Dilute λ1 k_BT/(η_s R_eo^3) of the C2D2 chain: the tabulated value where (N_K, h*_K) is in
data/U1_dilute.csv, else the cubic fit in ln(h*_K √N_K) through the table (as in the paper's scripts).
"""
function U1_dilute(NK::Real, hK::Real)
    for (N, h, U) in _UTAB
        (N == NK && isapprox(h, hK; rtol=1e-9)) && return U
    end
    z = log(hK*sqrt(NK)); p = _UFIT; return p[1]*z^3 + p[2]*z^2 + p[3]*z + p[4]
end

# ─────────────────────────────── the uniaxial dumbbell ───────────────────────────────
"""
    UDModel(NK, hK, phi; model=:oescui, Cphi=DEFAULT_C_PHI, UZ=U1_dilute(NK, hK), U1=nothing)

Single-mode uniaxial dumbbell. `model` is `:oescui` (shielded blob), `:barecui` (bare blob) or
`:fenep` (constant drag). The drag ratio ν is tabulated in ln E2 on 1500 points, as in the 0-D code.

`U1` sets the stress prefactor U₁ = λ₁ k_BT/(η_s R_eo³) at the given φ directly, for example from a measured
λ₁; the drag is unchanged. With `nothing` it is the model's own value, `UZ` (dilute) times ζ(1)/ζ_Z at this φ.
"""
struct UDModel
    NK::Float64; hK::Float64; phi::Float64; Cphi::Float64; model::Symbol
    U1::Float64; K::Float64; lg::Vector{Float64}; nutab::Vector{Float64}
end
function UDModel(NK, hK, phi; model::Symbol=:oescui, Cphi=DEFAULT_C_PHI, UZ=U1_dilute(NK, hK), U1::Union{Nothing,Real}=nothing)
    NK = float(NK); hK = float(hK); phi = float(phi)
    lg = collect(range(0.0, log(NK*0.99999); length=1500))
    if model === :fenep
        z0 = 1.0; nut = ones(length(lg))
    else
        kw = model === :oescui ? (drag_interp=:oescui, q_oes=0.25) :
             model === :barecui ? (drag_interp=:barecui,) : error("model must be :oescui, :barecui or :fenep")
        zeta(E) = first(drag_ratio_zimm(E, phi, hK, NK, :c2d2, :partialdraining; kw...))
        z0 = zeta(1.0); nut = [zeta(sqrt(exp(g)))/z0 for g in lg]
    end
    U1 = U1 === nothing ? UZ*z0 : float(U1)
    UDModel(NK, hK, phi, float(Cphi), model, U1, U1*phi/Cphi, lg, nut)
end
nu(d::UDModel, E2) = interp1(d.lg, d.nutab, log(max(E2, 1.0)))
ffac(d::UDModel, E2) = (d.NK - 1)/(d.NK - E2)
E2u(m) = (m + 2)/3
S(d::UDModel, m) = ffac(d, E2u(m))*m - 1
dSdm(d::UDModel, m) = begin f = ffac(d, E2u(m)); f + m*f^2/(3(d.NK - 1)) end
"""Steady uniaxial curve Wi_ss(m) of the UD model."""
Wi_ss(d::UDModel, m) = S(d, m)/(2nu(d, E2u(m))*m)
"""Free energy ΔA(m) and tension T_p = S - ΔA of the UD model (units n k_BT)."""
dA(NK, m) = begin f = (NK - 1)/(NK - E2u(m)); 1.5(NK - 1)*log(f) - 0.5log(m) end
Tp(d::UDModel, m) = S(d, m) - dA(d.NK, m)
"""
    psistar(NK, m) -> ψ*

Semenov energy cap ψ* = S/(S - ΔA) of the uniaxial dumbbell (paper Eq. cap); 1 where S - ΔA ≤ 0.
"""
function psistar(NK, m)
    m = max(m, 1 + 1e-9); f = (NK - 1)/(NK - E2u(m)); Sv = f*m - 1; D = Sv - dA(NK, m)
    D > 1e-12 ? Sv/D : 1.0
end
"""g = d ln(S - ΔA)/dm (drag independent) and S, for the capped onset and EC curve."""
function gD(NK, m)
    m = max(m, 1 + 1e-6); E2 = E2u(m); f = (NK - 1)/(NK - E2); Sv = f*m - 1
    dS = f + m*f^2/(3(NK - 1)); D = Sv - dA(NK, m)
    return (D > 1e-12 ? (dS - ((NK - 1)/(2(NK - E2)) - 0.5/m))/D : 1e12), Sv
end
"""
    Wi_ec(d, m; closure=:cap)

Elastocapillary (EC) curve: the strain rate at which the polymer tension keeps pace with the
capillary pressure. Linear closures (fixed cap): Wi = S/(ν(2m - S/(2S'))); energy cap:
Wi = S/(ν(2m - 1/(2g))), g = d ln T_p/dm (paper Eq. wiec).
"""
function Wi_ec(d::UDModel, m; closure::Symbol=:cap)
    Sv = S(d, m); n = nu(d, E2u(m))
    if closure === :cap
        E2 = E2u(m); D = Sv - dA(d.NK, m)
        dD = dSdm(d, m) - ((d.NK - 1)/(2(d.NK - E2)) - 0.5/m)
        g = D > 1e-12 ? dD/D : Inf
        return Sv/(n*(2m - 1/(2g)))
    else
        return Sv/(n*(2m - Sv/(2dSdm(d, m))))
    end
end
mgrid(d::UDModel; n=4000) = exp10.(range(0.0, log10(3d.NK*0.995 - 2); length=n))
"""Deepest fold (i_max, i_min) of W(m), ignoring folds shallower than min_depth."""
function turning(W; min_depth=0.03)
    dW = diff(W); best = (0, 0, 1.0 + min_depth)
    for i in 2:length(W)-1
        (dW[i-1] > 0 && dW[i] <= 0) || continue
        for j in i+1:length(W)-1
            if dW[j-1] < 0 && dW[j] >= 0
                W[i]/W[j] > best[3] && (best = (i, j, W[i]/W[j])); break
            end
        end
    end
    return best[1], best[2]
end
"""
    sc_point(d; closure=:cap) -> (m_sc, kind)

Stretch-to-coil point of the EC curve: its local minimum after the fold, else the inflexion
(minimum of d ln Wi_ec/d ln m) above m = 3.
"""
function sc_point(d::UDModel; closure::Symbol=:cap)
    m = mgrid(d); We = [Wi_ec(d, x; closure=closure) for x in m]
    _, i2 = turning(We)
    i2 > 0 && return m[i2], :fold
    lm, lW = log.(m), log.(We); sl = similar(lW)
    sl[1] = (lW[2]-lW[1])/(lm[2]-lm[1]); sl[end] = (lW[end]-lW[end-1])/(lm[end]-lm[end-1])
    for i in 2:length(m)-1; sl[i] = (lW[i+1]-lW[i-1])/(lm[i+1]-lm[i-1]); end
    ok = findall(m .> 3); i = ok[argmin(sl[ok])]
    return m[i], :inflexion
end

# ─────────────────────────────── viscocapillary curve ───────────────────────────────
"""Zero-De0 limit of the VC curve for the UD stretch, 3M_zz = P(Wi) (paper Eq. vc-rest)."""
Pvc0(x) = 1 + 2x + 3x^2 + 3x^3 + 1.5x^4
"""VC curve from an initial Wi0 (and 3M_zz = y0 there): paper Eq. vc-gen."""
vcgen(W, W0; y0=1.0) = Pvc0(W) + (y0 - Pvc0(W0))*(W/W0)^4*exp(2/W - 2/W0)
"""Effective initial Weissenberg number Wi_a of the affine VC line, as a function of Wi_in = H_v De0."""
function Wi0(Wi_in)
    a0 = 2/Wi_in
    a0 > 700 && return 2*24^-0.25
    G = 24exp(-a0)*(1 + a0 + a0^2/2 + a0^3/6 + a0^4/24)
    return 2*(24 - G + a0^4*exp(-a0))^-0.25
end
function Wi_in_from_Wi0(W0)
    W0 <= Wi0(1e-6)*1.0000001 && return NaN
    r = bisect(l -> Wi0(exp(l)) - W0, log(1e-4), log(1e5)); r === nothing ? NaN : exp(r)
end

# ─────────────────────────────── closures ───────────────────────────────
"""
Fixed cap ψ* of a linear closure X = X_v + (X_e - X_v) ψ/ψ*, X_e = (1 + ψ*)/2: `:lin2` ψ* = 2, `:lin1` ψ* = 1.
A constant X = X0 gives Wi = H0 (Π_c - Π_p/(2X0 - 1)), H0 = (2X0 - 1)/3: `:xv` (X = X_v) is the fixed cap
ψ* = 2X_v - 1; `:xe` (X = 3/2) is the same with De scaled by H0/H_v (see `defac`).
"""
capval(closure::Symbol) = closure === :lin2 ? 2.0 : closure === :lin1 ? 1.0 :
                          closure in (:xv, :xe) ? 2XV - 1 : error("closure must be :cap, :lin2, :lin1, :xv or :xe")
"""Physical De over the De of the equivalent H_v model: H_v/H0 for X = 3/2, else 1."""
defac(closure::Symbol) = closure === :xe ? HV/(2/3) : 1.0

# ─────────────────────────────── calculator (corner) ───────────────────────────────
# cap closure
psi_on_cap(th, NK) = begin m = max(3NK*th - 2, 1 + 1e-6); g = gD(NK, m)[1]; psistar(NK, m)/(4m*g) end
onfac_cap(th, NK) = begin m = max(3NK*th - 2, 1 + 1e-6); g = gD(NK, m)[1]; 1 - 1/(4m*g) end
function lhs_cap(th, NK)
    m = 3NK*th - 2; g, Sv = gD(NK, m); m = max(m, 1 + 1e-6); Sv = max(Sv, 1e-300)
    (Sv*m^-0.25*onfac_cap(th, NK)/psi_on_cap(th, NK))^(4/3)/(3NK*2^(4/3))
end
# linear closure (ψ* = 2 form; other fixed caps enter through the stress concentration)
lhs_lin(th) = begin f = 1/(1 - th); th*f^(8/3)*(1 - 1/(4f))^(4/3) end
theta_l(ton, AS) = begin f = 1/(1 - ton); k = AS*f^2*ton; k/(1 + k) end

"""
Onset stretch θ_on = M_on/N_K of the affine onset law lhs(θ) = CO x (Wi_a/WICS)^(4/3); `nothing` if no root.
With the energy cap, M_on = 1 (θ_on = 1/N_K) where the law would put the onset below the equilibrium
stretch, which happens for φ ≳ 1.5.
"""
function theta_onset(lhs, rhs, NK, cap::Bool)
    lo = cap ? 1/NK + 1e-12 : 1e-14
    cap && lhs(lo) >= rhs && return lo
    return bisect(t -> lhs(t) - rhs, lo, 1 - 1e-12)
end

"""Corner of the approximate trajectory: calculator route (affine onset law, snapback, EC curve)."""
function corner_calc(d::UDModel, closure::Symbol)
    NK = d.NK; cap = closure === :cap
    s = cap ? 1.0 : 2.0/capval(closure)                  # stress-concentration multiplier relative to ψ* = 2
    CO, AS = cap ? (CO_CAP, AS_CAP) : (CO_LIN, AS_LIN)
    pe = s*d.phi/d.Cphi; Keff = d.U1*pe
    msc, kind = sc_point(d; closure=(cap ? :cap : :lin))
    m = mgrid(d); We = [Wi_ec(d, x; closure=(cap ? :cap : :lin)) for x in m]
    x = 3^(4/3)/(NK*(3Keff)^(4/3))
    lhs = cap ? (t -> lhs_cap(t, NK)) : lhs_lin
    th_on(W0) = theta_onset(lhs, CO*x*(W0/WICS)^(4/3), NK, cap)
    ton0 = th_on(Wi0(1e-8)); ton0 === nothing && return nothing
    ml0 = 3NK*theta_l(ton0, AS) - 2
    Wbar = Wi_ec(d, max(ml0, msc); closure=(cap ? :cap : :lin))
    mstart = max(ml0, msc)
    j = findfirst(i -> m[i] > mstart && We[i] >= 1.5Wbar, eachindex(m))
    out = (x=x, th_on0=ton0, m_sc=msc, sc_kind=kind, Wiebar_calc=Wbar, th_onc=NaN, De0bar=NaN, Debar=NaN, W0c=NaN)
    j === nothing && return out
    mlc = exp(interp1(log.(We[j-1:j]), log.(m[j-1:j]), log(1.5Wbar)))
    tlc = (mlc + 2)/(3NK); r_ = tlc/(1 - tlc)
    tonc = bisect(t -> AS*t/(1 - t)^2 - r_, 1e-14, 1 - 1e-12)
    W0c = WICS*(lhs(tonc)/(CO*x))^0.75; Wi_in = Wi_in_from_Wi0(W0c)
    mon = 3NK*tonc - 2
    Deonbar = if cap
        d.U1*(d.phi/d.Cphi)*gD(NK, mon)[2]/psi_on_cap(tonc, NK)
    else
        2Keff*S(d, mon)/(1 - tonc)
    end
    return merge(out, (th_onc=tonc, De0bar=isfinite(Wi_in) ? Wi_in/HV : NaN, Debar=isfinite(Wi_in) ? Deonbar : NaN, W0c=W0c))
end

# ─────────────────────────────── plateau rule ───────────────────────────────
"""
    onset_chi(n, w) -> χ_on

Onset condition χ = 1/(4n(1 - Wi_ss/Wi)) with Wi = A(1 - χ)/χ and w = Wi_ss/A. It is the quadratic
4n(1 + w)χ² - (4n + 1)χ + 1 = 0, and the onset is its smaller root (the first one met as the polymer takes
over the capillary pressure). Without a real root there is no onset at this stretch; the value returned is
then χ = 1/(1 + w), where Wi has fallen to Wi_ss.
"""
function onset_chi(n, w)
    (n > 0 && w > 0) || return 1/(4n)
    b = 4n + 1; disc = b^2 - 16n*(1 + w)
    return disc < 0 ? 1/(1 + w) : 2/(b + sqrt(disc))
end
"""
Plateau of the approximate trajectory (zero-De0 limit): onset where the stretch on the zero-De0
VC curve, at Wi/KP, equals the onset stretch, with the full onset relation
χ_on = 1/(4n(1 - Wi_ss/Wi)), n = m g; then the snapback map to the landing and the EC curve.
"""
function plateau_rule(d::UDModel, closure::Symbol, msc::Real)
    NK = d.NK; cap = closure === :cap
    psis = cap ? NaN : capval(closure)
    T(m) = cap ? Tp(d, m) : S(d, m)/psis
    gfun(m) = cap ? gD(NK, m)[1] : dSdm(d, m)/S(d, m)
    AS = cap ? AS_CAP : AS_LIN
    function onset_at(m)
        n = m*gfun(m); A = HV*d.K*T(m); Wss = Wi_ss(d, m)
        ch = onset_chi(n, Wss/A)
        return ch, A*(1 - ch)/ch
    end
    g_on(lm) = begin W = onset_at(exp(lm))[2]; W > 0 ? log(Pvc0(W/KP)) - lm : 50.0 end
    lg = collect(range(log(1.05), log(3NK*0.95); length=500)); gv = g_on.(lg)
    ks = [k for k in 1:length(lg)-1 if sign(gv[k]) != sign(gv[k+1])]
    isempty(ks) && return nothing
    k = ks[end]; m_on = exp(bisect(g_on, lg[k], lg[k+1]))
    ch, W_on = onset_at(m_on); De_on = d.K*T(m_on)/ch
    m_ld = 3NK*theta_l((m_on + 2)/(3NK), AS) - 2
    m_el = max(m_ld, msc)
    W_e = Wi_ec(d, m_el; closure=(cap ? :cap : :lin))
    return (m_on=m_on, chi_on=ch, Wi_on=W_on, De_on=De_on, m_ld=m_ld, m_el=m_el, Wiebar=W_e,
            Wi_ld=Wi_ec(d, m_ld; closure=(cap ? :cap : :lin)), M_ld=(m_ld + 2)/3)
end

# ─────────────────────────────── normalizers ───────────────────────────────
"""
    normalizers(d::UDModel; closure=:cap) -> NamedTuple

The normalizers of the paper for one family (N_K, h*_K, φ, C_φ):

* `Wiebar`  plateau elastic-point Weissenberg number (plateau rule)
* `De_plat` plateau onset Deborah number, and `Caebar = Wiebar/De_plat`
* `Debar`   corner onset Deborah number (calculator), `De0bar` the corresponding initial De0
* `Caec`    Ca_e at the corner, 1.5 Wiebar/Debar (the master-plot normalizer)
* `phi_over_phimin` = (φ/C_φ) U1 N_K^(3/4) (valid if ≥ 0.97), `th_on0` and other diagnostics.

`closure` is `:cap` (paper default), `:lin2`, `:lin1`, `:xv` or `:xe`. Entries are NaN outside the procedure's range.
"""
function normalizers(d::UDModel; closure::Symbol=:cap)
    s = closure === :cap ? 1.0 : 2.0/capval(closure); fd = defac(closure)
    c = corner_calc(d, closure)
    ratio = s*d.K*d.NK^0.75
    c === nothing && return (Wiebar=NaN, De_plat=NaN, Caebar=NaN, Debar=NaN, De0bar=NaN, Caec=NaN,
                              phi_over_phimin=ratio, m_sc=NaN, valid=false)
    p = plateau_rule(d, closure, c.m_sc)
    W = p === nothing ? NaN : p.Wiebar; Dp = p === nothing ? NaN : p.De_on
    Dp *= fd; Db = c.Debar*fd; D0 = c.De0bar*fd
    return (Wiebar=W, De_plat=Dp, Caebar=W/Dp, Debar=Db, De0bar=D0, Caec=1.5W/Db,
            phi_over_phimin=ratio, m_sc=c.m_sc, Wiebar_calc=c.Wiebar_calc, th_on0=c.th_on0, th_onc=c.th_onc,
            valid=(ratio >= 0.97 && isfinite(W) && isfinite(c.Debar)))
end
"""Predicted onset stretch θ_on = M_on/N_K of a run at De0 (calculator), for the validity test θ_on ≤ 0.34."""
function theta_on_pred(d::UDModel, De0; closure::Symbol=:cap)
    c = corner_calc(d, closure); cap = closure === :cap
    lhs = cap ? (t -> lhs_cap(t, d.NK)) : lhs_lin; CO = cap ? CO_CAP : CO_LIN
    r = theta_onset(lhs, CO*c.x*(Wi0(HV*De0/defac(closure))/WICS)^(4/3), d.NK, cap); r === nothing ? NaN : r
end
"""
    predict_run(d, De0; closure=:cap) -> (theta_on, De_on, Wi_e, Ca_e)

Predicted onset stretch, onset Deborah number (calculator: affine VC route and onset law), elastic-point
Wi from the master curve, and Ca_e = Wi_e/De_on, of a run started from equilibrium at De0. The calculator was
fitted at the corner; near the plateau its onset De is less accurate than the plateau rule.
"""
function predict_run(d::UDModel, De0; closure::Symbol=:cap)
    n = normalizers(d; closure=closure); th = theta_on_pred(d, De0; closure=closure); fd = defac(closure)
    W0 = Wi0(HV*De0/fd); Mon = 3d.NK*th - 2; f = 1/(1 - th)
    of = closure === :cap ? onfac_cap(th, d.NK) : 1 - 1/(4f)
    Don = fd*W0*Mon^0.25/(HV*of)
    x = Don/n.Debar; mp = closure === :cap ? (d.model === :fenep ? :fenep : d.model) : :oescui
    Ca = n.Caec*master_curve(x; closure=(closure === :cap ? :cap : :lin2), model=mp)
    return (theta_on=th, De_on=Don, Wi_e=Ca*Don, Ca_e=Ca)
end

# ─────────────────────────────── master curve ───────────────────────────────
const _FITS = let
    rows = [split(l, ',') for l in readlines(joinpath(DATA, "master_fits.csv"))[2:end] if !isempty(strip(l))]
    Dict((Symbol(r[1]), Symbol(r[2])) => (parse(Float64, r[3]), parse(Float64, r[4]), parse(Float64, r[7])) for r in rows)
end
"""(m, q, xmax) of the master curve for a closure and model (data/master_fits.csv)."""
master_params(; closure::Symbol=:cap, model::Symbol=:oescui) = _FITS[(closure, model)]
"""
    master_curve(x; closure=:cap, model=:oescui) -> Ca_e/Ca_e,c

Master curve f(x)/(1.5x), x = De/De-bar, f = (1 + a x^m)^(q/m), a = 1.5^(m/q) - 1.
"""
function master_curve(x; closure::Symbol=:cap, model::Symbol=:oescui)
    m, q, _ = master_params(; closure=closure, model=model)
    (1 + (1.5^(m/q) - 1)*x^m)^(q/m)/(1.5x)
end

# ─────────────────────────────── h*_K extraction ───────────────────────────────
"""
    extract_hsk(NK, phi, Wi_e, De_on; closure=:cap, model=:oescui, Cphi=DEFAULT_C_PHI,
                U1=nothing, hgrid=logspace(0.003, 1.0, 46)) -> NamedTuple

h*_K of a sample from one measured elastic point: Wi_e and the onset Deborah number De_on
(= De0 R0/R_on). On each grid value of h*_K the normalizers give the predicted
Ca_e,pred = Ca_e,c F(De_on/De-bar); h*_K is where Ca_e,pred = Wi_e/De_on (log interpolation).
For an experiment give `U1` = λ₁ k_BT/(η_s R_eo³) with the measured λ₁, the one in Wi_e and De_on; it then holds for
every h*_K. With `nothing` U₁ is the model's value at each h*_K (simulations).
Returns `hK` (the root, NaN if none), `roots` (all roots), and the curve (`hgrid`, `Ca_pred`, `Ca_meas`).
"""
function extract_hsk(NK, phi, Wi_e, De_on; closure::Symbol=:cap, model::Symbol=:oescui, Cphi=DEFAULT_C_PHI,
                     U1::Union{Nothing,Real}=nothing, hgrid=logspace(0.003, 1.0, 46), cache=nothing)
    Ca = Wi_e/De_on; Cp = fill(NaN, length(hgrid))
    for (i, h) in enumerate(hgrid)
        key = (NK, round(h; sigdigits=8), phi, closure, model, Cphi, U1)
        n = if cache !== nothing && haskey(cache, key)
            cache[key]
        else
            v = try normalizers(UDModel(NK, round(h; sigdigits=8), phi; model=model, Cphi=Cphi, U1=U1); closure=closure) catch; nothing end
            cache !== nothing && (cache[key] = v); v
        end
        n === nothing && continue
        Cp[i] = n.Caec*master_curve(De_on/n.Debar; closure=closure, model=model)
    end
    g = log.(Cp ./ Ca); roots = Float64[]
    for j in 1:length(hgrid)-1
        (isfinite(g[j]) && isfinite(g[j+1]) && sign(g[j]) != sign(g[j+1])) || continue
        t = g[j]/(g[j] - g[j+1]); push!(roots, exp(log(hgrid[j]) + t*(log(hgrid[j+1]) - log(hgrid[j]))))
    end
    return (hK=isempty(roots) ? NaN : roots[1], roots=roots, hgrid=collect(hgrid), Ca_pred=Cp, Ca_meas=Ca)
end

# ─────────────────────────────── approximate trajectories ───────────────────────────────
"""EC march from the landing: dm/dε = m/(2n), n = m g; dt = De0 dε/Wi_ec(m); R = R0 exp(-ε/2). RK4 in ε."""
function ec_march(d::UDModel, m0, R0, t0, De0; closure::Symbol=:cap, h=0.005, emax=60.0)
    mstop = 3d.NK*0.95 - 2; cl = closure === :cap ? :cap : :lin
    gf(m) = closure === :cap ? gD(d.NK, m)[1] : dSdm(d, m)/S(d, m)
    rhs(m) = begin mm = min(m, mstop); (mm/(2mm*gf(mm)), De0/Wi_ec(d, mm; closure=cl)) end
    e, m, t = 0.0, m0, t0; ts, Rs, ms = [t], [R0], [m]
    while e < emax && m < mstop
        k1 = rhs(m); k2 = rhs(m + h/2*k1[1]); k3 = rhs(m + h/2*k2[1]); k4 = rhs(m + h*k3[1])
        m += h/6*(k1[1] + 2k2[1] + 2k3[1] + k4[1]); t += h/6*(k1[2] + 2k2[2] + 2k3[2] + k4[2]); e += h
        push!(ts, t); push!(Rs, R0*exp(-e/2)); push!(ms, m)
    end
    return ts, Rs, ms
end
"""
    plateau_trajectory(d; closure=:cap) -> NamedTuple

Approximate trajectory in the zero-De0 limit: the zero-De0 VC curve up to the
onset stretch, the onset point (Wi = KP × the VC value), the snapback to the landing, then the EC
curve through the elastic point. Returns the curve in the (Wi, M) plane (`Wi`, `M`), the predicted
points (`onset`, `landing`, `elastic`, each (Wi, M)), the onset De, and R(t) of the reconstruction
(`t_vc`, `R_vc`, `t_ec`, `R_ec`) with R in units of R0 and t in viscocapillary times, for De0 = 1.
"""
function plateau_trajectory(d::UDModel; closure::Symbol=:cap, De0=1.0)
    closure === :xe && error("trajectories for X = 3/2: use :xv and scale De by defac(:xe)")
    msc, _ = sc_point(d; closure=(closure === :cap ? :cap : :lin))
    p = plateau_rule(d, closure, msc); p === nothing && return nothing
    cl = closure === :cap ? :cap : :lin
    xs = logspace(0.05, p.Wi_on/KP, 300)
    W = vcat(collect(xs), [p.Wi_on, p.Wi_ld]); M = vcat((Pvc0.(xs) .+ 2)./3, [(p.m_on + 2)/3, (p.m_ld + 2)/3])
    ms = logspace(p.m_ld, 3d.NK*0.95 - 2, 400)
    append!(W, [Wi_ec(d, x; closure=cl) for x in ms]); append!(M, (ms .+ 2)./3)
    T(m) = closure === :cap ? Tp(d, m) : S(d, m)
    R_on = De0/p.De_on; R_ld = R_on/(p.chi_on*T(p.m_ld)/T(p.m_on)); t_on = 2(1 - R_on)/HV
    tg, Rg, _ = ec_march(d, p.m_ld, R_ld, t_on, De0; closure=closure)
    tv = collect(range(0, t_on; length=100))
    return (Wi=W, M=M, onset=(p.Wi_on, (p.m_on + 2)/3), landing=(p.Wi_ld, (p.m_ld + 2)/3),
            elastic=(p.Wiebar, (p.m_el + 2)/3), De_on=p.De_on, Caebar=p.Wiebar/p.De_on,
            t_vc=tv, R_vc=1 .- HV .* tv ./ 2, t_ec=tg, R_ec=Rg)
end
"""
    corner_trajectory(d; closure=:cap, KO=0.826) -> NamedTuple

Approximate trajectory at the predicted corner, built backwards from the plateau:
the elastic point at 1.5 Wi_e-bar(calculator) on the EC curve, the snapback back to the onset, and the
affine VC line M_vc ≈ (1/3)(Wi/Wi_a)^4 down to Wi_a, which fixes Wi0 = H_v De0-bar. Returns the
reconstructed (Wi, M) path from Wi0 (along the VC curve from Wi0, Eq. vc-gen), the points
`start` (Wi0, 1), `origin` (Wi_a, 1), `onset`, `landing`, and R(t) as in `plateau_trajectory`.
"""
function corner_trajectory(d::UDModel; closure::Symbol=:cap, KO=0.826)
    closure === :xe && error("trajectories for X = 3/2: use :xv and scale De by defac(:xe)")
    c = corner_calc(d, closure); (c === nothing || !isfinite(c.De0bar)) && return nothing
    NK = d.NK; cl = closure === :cap ? :cap : :lin; AS = closure === :cap ? AS_CAP : AS_LIN
    m_onc = 3NK*c.th_onc - 2; m_lc = 3NK*theta_l(c.th_onc, AS) - 2; W_lc = Wi_ec(d, m_lc; closure=cl)
    Wio = HV*c.De0bar; W0c = Wi0(Wio); W_onc = KO*W0c*m_onc^0.25
    ws = logspace(Wio, 3W_onc, 300); xs = ws[ws .<= W_onc/KO]
    W = vcat(collect(xs), [W_onc, W_lc]); M = vcat([(vcgen(w, Wio) + 2)/3 for w in xs], [(m_onc + 2)/3, (m_lc + 2)/3])
    ms = logspace(m_lc, 3NK*0.95 - 2, 400); append!(W, [Wi_ec(d, x; closure=cl) for x in ms]); append!(M, (ms .+ 2)./3)
    T(m) = closure === :cap ? Tp(d, m) : S(d, m)
    chc = closure === :cap ? 1 - onfac_cap(c.th_onc, NK) : 1/(4/(1 - c.th_onc))
    Deonc = d.K*T(m_onc)/chc; R_onc = c.De0bar/Deonc; R_lc = R_onc/(chc*T(m_lc)/T(m_onc)); t_onc = 2(1 - R_onc)/HV
    tg, Rg, _ = ec_march(d, m_lc, R_lc, t_onc, c.De0bar; closure=closure)
    tv = collect(range(0, t_onc; length=100))
    return (Wi=W, M=M, start=(Wio, 1.0), origin=(W0c, 1.0), onset=(W_onc, (m_onc + 2)/3), landing=(W_lc, (m_lc + 2)/3),
            De0bar=c.De0bar, Debar=c.Debar, Wiebar_calc=c.Wiebar_calc,
            t_vc=tv, R_vc=1 .- HV .* tv ./ 2, t_ec=tg, R_ec=Rg)
end

end # module
