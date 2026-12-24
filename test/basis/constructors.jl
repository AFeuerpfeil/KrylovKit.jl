# Tests for algorithm structs, backward-compatible & full-arity constructors,
# selector forwarding, iterator constructors, and alg_rrule propagation (§2, §8).

using KrylovKit: AbstractBasisSpec, OrthonormalBasisSpec, StridedBasisSpec, allocate_basis
using Zygote

struct DummyCtorBasisSpec <: AbstractBasisSpec
    tag::Int
end
KrylovKit.allocate_basis(::DummyCtorBasisSpec, v::T, maxdim::Int) where {T} =
    allocate_basis(OrthonormalBasisSpec(), v, maxdim)

@testset "Basis spec hierarchy & KrylovDefaults" begin
    @test OrthonormalBasisSpec <: AbstractBasisSpec
    @test StridedBasisSpec <: AbstractBasisSpec
    @test KrylovDefaults.basis === OrthonormalBasisSpec()
    @test isconcretetype(typeof(KrylovDefaults.basis))
    @test @inferred(OrthonormalBasisSpec()) === OrthonormalBasisSpec()
    @test @inferred(StridedBasisSpec()) === StridedBasisSpec()
end

@testset "All 8 algorithm structs & backward-compat constructors" begin
    orth = ModifiedGramSchmidt2()
    O = typeof(orth)
    def = OrthonormalBasisSpec()
    custom = DummyCtorBasisSpec(42)

    # Helper to mimic ConstructionBase.constructorof / Accessors.@set rebuild
    rebuild(alg, new_fields...) = Base.typename(typeof(alg)).wrapper(new_fields...)

    # 1. Lanczos (6-arg compat, 6-arg {O,S}, 7-arg full, kwarg)
    a6 = @inferred Lanczos(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL)
    a6p = @inferred Lanczos{O, Float64}(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL)
    a7 = @inferred Lanczos(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL, custom)
    ak = @inferred Lanczos(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = true, verbosity = SILENT_LEVEL)
    akc = @inferred Lanczos(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = true, verbosity = SILENT_LEVEL, basis = custom)
    @test a6.basis === def && a6p.basis === def && ak.basis === def
    @test a7.basis === custom && akc.basis === custom
    @test a6 == a6p == ak
    @test a7 == akc
    @test a6 != a7
    @test rebuild(a7, a7.orth, a7.krylovdim, a7.maxiter, 1.0e-8, a7.eager, a7.verbosity, a7.basis).basis === custom

    # 2. BlockLanczos (7-arg compat, 7-arg {O,S}, 8-arg full, kwarg)
    b7 = @inferred BlockLanczos(orth, 40, 80, 1.0e-10, 1.0e-11, false, SILENT_LEVEL)
    b7p = @inferred BlockLanczos{O, Float64}(orth, 40, 80, 1.0e-10, 1.0e-11, false, SILENT_LEVEL)
    b8 = @inferred BlockLanczos(orth, 40, 80, 1.0e-10, 1.0e-11, false, SILENT_LEVEL, custom)
    bk = @inferred BlockLanczos(; orth, krylovdim = 40, maxiter = 80, tol = 1.0e-10, qr_tol = 1.0e-11, eager = false, verbosity = SILENT_LEVEL)
    bkc = @inferred BlockLanczos(; orth, krylovdim = 40, maxiter = 80, tol = 1.0e-10, qr_tol = 1.0e-11, eager = false, verbosity = SILENT_LEVEL, basis = custom)
    @test b7.basis === def && b7p.basis === def && bk.basis === def
    @test b8.basis === custom && bkc.basis === custom
    @test b7 == b7p == bk && b8 == bkc && b7 != b8
    @test rebuild(b8, b8.orth, b8.krylovdim, b8.maxiter, 1.0e-8, b8.qr_tol, b8.eager, b8.verbosity, b8.basis).basis === custom

    # 3. GKL (6-arg compat, 6-arg {O,S}, 7-arg full, kwarg)
    g6 = @inferred GKL(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL)
    g6p = @inferred GKL{O, Float64}(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL)
    g7 = @inferred GKL(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL, custom)
    gk = @inferred GKL(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = false, verbosity = SILENT_LEVEL)
    gkc = @inferred GKL(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = false, verbosity = SILENT_LEVEL, basis = custom)
    @test g6.basis === def && g6p.basis === def && gk.basis === def
    @test g7.basis === custom && gkc.basis === custom
    @test g6 == g6p == gk && g7 == gkc && g6 != g7
    @test rebuild(g7, g7.orth, g7.krylovdim, g7.maxiter, 1.0e-8, g7.eager, g7.verbosity, g7.basis).basis === custom

    # 4. Arnoldi (6-arg compat, 6-arg {O,S}, 7-arg full, kwarg)
    r6 = @inferred Arnoldi(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL)
    r6p = @inferred Arnoldi{O, Float64}(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL)
    r7 = @inferred Arnoldi(orth, 25, 80, 1.0e-10, true, SILENT_LEVEL, custom)
    rk = @inferred Arnoldi(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = true, verbosity = SILENT_LEVEL)
    rkc = @inferred Arnoldi(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = true, verbosity = SILENT_LEVEL, basis = custom)
    @test r6.basis === def && r6p.basis === def && rk.basis === def
    @test r7.basis === custom && rkc.basis === custom
    @test r6 == r6p == rk && r7 == rkc && r6 != r7
    @test rebuild(r7, r7.orth, r7.krylovdim, r7.maxiter, 1.0e-8, r7.eager, r7.verbosity, r7.basis).basis === custom

    # 5. BiArnoldi (6-arg compat, 6-arg {O,S}, 7-arg full, kwarg)
    ba6 = @inferred BiArnoldi(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL)
    ba6p = @inferred BiArnoldi{O, Float64}(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL)
    ba7 = @inferred BiArnoldi(orth, 25, 80, 1.0e-10, false, SILENT_LEVEL, custom)
    bak = @inferred BiArnoldi(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = false, verbosity = SILENT_LEVEL)
    bakc = @inferred BiArnoldi(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, eager = false, verbosity = SILENT_LEVEL, basis = custom)
    @test ba6.basis === def && ba6p.basis === def && bak.basis === def
    @test ba7.basis === custom && bakc.basis === custom
    @test ba6 == ba6p == bak && ba7 == bakc && ba6 != ba7
    @test rebuild(ba7, ba7.orth, ba7.krylovdim, ba7.maxiter, 1.0e-8, ba7.eager, ba7.verbosity, ba7.basis).basis === custom

    # 6. GolubYe (5-arg compat, 5-arg {O,S}, 6-arg full, kwarg)
    gy5 = @inferred GolubYe(orth, 25, 80, 1.0e-10, SILENT_LEVEL)
    gy5p = @inferred GolubYe{O, Float64}(orth, 25, 80, 1.0e-10, SILENT_LEVEL)
    gy6 = @inferred GolubYe(orth, 25, 80, 1.0e-10, SILENT_LEVEL, custom)
    gyk = @inferred GolubYe(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, verbosity = SILENT_LEVEL)
    gykc = @inferred GolubYe(; orth, krylovdim = 25, maxiter = 80, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = custom)
    @test gy5.basis === def && gy5p.basis === def && gyk.basis === def
    @test gy6.basis === custom && gykc.basis === custom
    @test gy5 == gy5p == gyk && gy6 == gykc && gy5 != gy6
    @test rebuild(gy6, gy6.orth, gy6.krylovdim, gy6.maxiter, 1.0e-8, gy6.verbosity, gy6.basis).basis === custom

    # 7. GMRES (5-arg & 6-arg compat, 5-arg & 6-arg {O,S}, 7-arg full, kwarg)
    gm5 = @inferred GMRES(orth, 80, 25, 1.0e-10, SILENT_LEVEL)
    gm6 = @inferred GMRES(orth, 80, 25, 1.0e-10, SILENT_LEVEL, 4)
    gm5p = @inferred GMRES{O, Float64}(orth, 80, 25, 1.0e-10, SILENT_LEVEL)
    gm6p = @inferred GMRES{O, Float64}(orth, 80, 25, 1.0e-10, SILENT_LEVEL, 4)
    gm7 = @inferred GMRES(orth, 80, 25, 1.0e-10, SILENT_LEVEL, 4, custom)
    gmk = @inferred GMRES(; orth, maxiter = 80, krylovdim = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL, deflationdim = 4)
    gmkc = @inferred GMRES(; orth, maxiter = 80, krylovdim = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL, deflationdim = 4, basis = custom)
    @test gm5.deflationdim == 0 && gm5.basis === def
    @test gm5p.deflationdim == 0 && gm5p.basis === def
    @test gm6.deflationdim == 4 && gm6.basis === def
    @test gm6p.deflationdim == 4 && gm6p.basis === def
    @test gm7.basis === custom && gmkc.basis === custom
    @test gm5 == gm5p && gm6 == gm6p == gmk && gm7 == gmkc && gm6 != gm7
    @test rebuild(gm7, gm7.orth, gm7.maxiter, gm7.krylovdim, 1.0e-8, gm7.verbosity, gm7.deflationdim, gm7.basis).basis === custom

    # 8. LSMR (5-arg compat, 5-arg {O,S}, 6-arg full, kwarg)
    ls5 = @inferred LSMR(orth, 80, 25, 1.0e-10, SILENT_LEVEL)
    ls5p = @inferred LSMR{O, Float64}(orth, 80, 25, 1.0e-10, SILENT_LEVEL)
    ls6 = @inferred LSMR(orth, 80, 25, 1.0e-10, SILENT_LEVEL, custom)
    lsk = @inferred LSMR(; orth, maxiter = 80, krylovdim = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL)
    lskc = @inferred LSMR(; orth, maxiter = 80, krylovdim = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = custom)
    @test ls5.basis === def && ls5p.basis === def && lsk.basis === def
    @test ls6.basis === custom && lskc.basis === custom
    @test ls5 == ls5p == lsk && ls6 == lskc && ls5 != ls6
    @test rebuild(ls6, ls6.orth, ls6.maxiter, ls6.krylovdim, 1.0e-8, ls6.verbosity, ls6.basis).basis === custom
    # Verify LSMR default krylovdim matches KrylovDefaults.krylovdim[]
    @test LSMR().krylovdim == KrylovDefaults.krylovdim[]
end

@testset "Selectors: eigselector, linselector, bieigsolve, geneigselector" begin
    custom = DummyCtorBasisSpec(7)
    A_sym = randn(12, 12); A_sym = (A_sym + A_sym') / 2
    A_spd = A_sym' * A_sym + I
    A_ns = randn(12, 12)
    b = randn(12)
    f = x -> A_ns * x

    # eigselector (function & matrix)
    @test KrylovKit.eigselector(f, Float64; ishermitian = true, basis = custom).basis === custom
    @test KrylovKit.eigselector(f, Float64; ishermitian = false, basis = custom).basis === custom
    @test KrylovKit.eigselector(f, Float64; Tx = Block{Vector{Float64}}, ishermitian = true, basis = custom).basis === custom
    @test KrylovKit.eigselector(A_sym, Float64; basis = custom).basis === custom
    @test KrylovKit.eigselector(A_ns, Float64; basis = custom).basis === custom
    @test KrylovKit.eigselector(A_sym, Float64; Tx = Block{Vector{Float64}}, basis = custom).basis === custom

    # linselector (CG ignores basis, accepts alg_rrule; GMRES forwards basis)
    cg_f = KrylovKit.linselector(f, b, Float64; ishermitian = true, isposdef = true, basis = custom, alg_rrule = nothing)
    @test cg_f isa CG
    cg_m = KrylovKit.linselector(A_spd, b, Float64; basis = custom, alg_rrule = nothing)
    @test cg_m isa CG
    gm_f = KrylovKit.linselector(f, b, Float64; basis = custom, alg_rrule = nothing)
    @test gm_f isa GMRES && gm_f.basis === custom
    gm_m = KrylovKit.linselector(A_ns, b, Float64; basis = custom, alg_rrule = nothing)
    @test gm_m isa GMRES && gm_m.basis === custom

    # bieigsolve forwards basis kwarg
    vals, (vs, ws), (iv, iw) = bieigsolve(A_ns, b, randn(12), 2, :LR; krylovdim = 12, maxiter = 10, tol = 1.0e-10, basis = custom, verbosity = SILENT_LEVEL)
    @test iv.converged >= 2 && iw.converged >= 2

    # geneigselector forwards basis kwarg
    gy = KrylovKit.geneigselector((A_sym, A_spd), Float64; basis = custom)
    @test gy isa GolubYe && gy.basis === custom
end

@testset "Iterator constructors (backward-compat & full-arity)" begin
    custom = DummyCtorBasisSpec(9)
    orth = ModifiedGramSchmidt2()
    A = randn(10, 10); A = (A + A') / 2
    x0 = randn(10)
    bx0 = Block([randn(10), randn(10)])

    # 3-arg LanczosIterator(f, x0, orth) (MPSKitTaSK compat)
    it3 = @inferred LanczosIterator(A, x0, orth)
    @test it3.basis === OrthonormalBasisSpec()
    @test it3.maxdim == KrylovDefaults.krylovdim[]
    # partially-parameterized 3-param compat shim (fdc8803)
    it3p = @inferred LanczosIterator{typeof(A), typeof(x0), typeof(orth)}(A, x0, orth, true)
    @test it3p.basis === OrthonormalBasisSpec() && it3p.maxdim == KrylovDefaults.krylovdim[]
    @test it3p.keepvecs === true
    # full 6-arg unparameterized outer ctor
    it6 = @inferred LanczosIterator(A, x0, orth, true, custom, 15)
    @test it6.basis === custom && it6.maxdim == 15
    itkw = @inferred LanczosIterator(A, x0, orth; basis = custom, maxdim = 15)
    @test itkw.basis === custom && itkw.maxdim == 15

    # ArnoldiIterator
    ia = @inferred ArnoldiIterator(A, x0, orth; basis = custom, maxdim = 16)
    @test ia.basis === custom && ia.maxdim == 16
    ia5 = @inferred ArnoldiIterator(A, x0, orth, custom, 16)
    @test ia5.basis === custom && ia5.maxdim == 16
    ia3p = @inferred ArnoldiIterator{typeof(A), typeof(x0), typeof(orth)}(A, x0, orth)
    @test ia3p.basis === OrthonormalBasisSpec() && ia3p.maxdim == KrylovDefaults.krylovdim[]
    # 3-param compat ctor converts arguments like the fdc8803 default ctor
    ia3c = ArnoldiIterator{typeof(A), Vector{Float64}, typeof(orth)}(A, Float32.(x0), orth)
    @test ia3c.x₀ isa Vector{Float64}
    @test ia3c.x₀ == Float64.(Float32.(x0))
    @test ia3c.basis === OrthonormalBasisSpec() && ia3c.maxdim == KrylovDefaults.krylovdim[]

    # BlockLanczosIterator
    ib = @inferred BlockLanczosIterator(A, bx0, 18, orth, 1.0e-12; basis = custom)
    @test ib.basis === custom && ib.maxdim == 18
    ib6 = @inferred BlockLanczosIterator(A, bx0, 18, orth, 1.0e-12, custom)
    @test ib6.basis === custom && ib6.maxdim == 18
    ib4p = @inferred BlockLanczosIterator{typeof(A), eltype(bx0.vec), typeof(orth), Float64}(A, bx0, 18, orth, 1.0e-12)
    @test ib4p.basis === OrthonormalBasisSpec() && ib4p.maxdim == 18 && ib4p.qr_tol == 1.0e-12

    # GKLIterator
    ig = @inferred GKLIterator(A, x0, orth, true; basis = custom, maxdim = 14)
    @test ig.basis === custom && ig.maxdim == 14
    ig6 = @inferred GKLIterator(A, x0, orth, true, custom, 14)
    @test ig6.basis === custom && ig6.maxdim == 14
    ig3p = @inferred GKLIterator{typeof(A), typeof(x0), typeof(orth)}(A, x0, orth, true)
    @test ig3p.basis === OrthonormalBasisSpec() && ig3p.maxdim == KrylovDefaults.krylovdim[]
    @test ig3p.keepvecs === true

    # BiArnoldiIterator (incl. 5-arg positional)
    iba = @inferred BiArnoldiIterator(A, x0, x0, orth; basis = custom, maxdim = 14)
    @test iba.iterVH.basis === custom && iba.iterWK.basis === custom
    iba5 = @inferred BiArnoldiIterator(A, x0, x0, orth, orth; basis = custom, maxdim = 14)
    @test iba5.iterVH.basis === custom && iba5.iterWK.basis === custom
end

@testset "alg_rrule propagation & AD Tuple fallback (all 6 sites)" begin
    # Verify Zygote reverse-mode succeeds with StridedBasisSpec (where augmented
    # Tuple vectors inside pullbacks must fall back cleanly to OrthonormalBasis).
    spec = StridedBasisSpec()
    m = 10
    A_sym = randn(m, m); A_sym = (A_sym + A_sym') / 2
    A_ns = randn(m, m)
    A_rect = randn(m + 2, m)
    x0 = randn(m)
    x0_r = randn(m + 2)

    # eigsolve (Lanczos & Arnoldi & selector)
    g1 = Zygote.gradient(A -> real(eigsolve(A, x0, 1, :SR, Lanczos(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))[1][1]), A_sym)
    @test all(isfinite, g1[1])

    g2 = Zygote.gradient(A -> real(eigsolve(A, x0, 1, :LR, Arnoldi(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))[1][1]), A_ns)
    @test all(isfinite, g2[1])

    g3 = Zygote.gradient(A -> real(eigsolve(A, x0, 1, :SR; ishermitian = true, krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec)[1][1]), A_sym)
    @test all(isfinite, g3[1])

    # eigsolve (BlockLanczos): upstream KrylovKitChainRulesCoreExt defines
    # compute_eigsolve_pullback_data for Lanczos/Arnoldi/GMRES/BiCGStab only (not BlockLanczos+Arnoldi).
    # Exercise alg_rrule forwarding with GMRES (which does support BlockLanczos via generic rrule).
    bx0 = Block([randn(m), randn(m)])
    g4 = Zygote.gradient(
        A -> real(eigsolve(
            A, bx0, 1, :SR,
            BlockLanczos(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec);
            alg_rrule = GMRES(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec),
        )[1][1]),
        A_sym,
    )
    @test all(isfinite, g4[1])

    # svdsolve (GKL, kwarg & explicit alg)
    g5 = Zygote.gradient(A -> svdsolve(A, x0_r, 1, :LR, GKL(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))[1][1], A_rect)
    @test all(isfinite, g5[1])

    g6 = Zygote.gradient(A -> svdsolve(A, x0_r, 1, :LR; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec)[1][1], A_rect)
    @test all(isfinite, g6[1])

    # linsolve (GMRES, verifies Tuple/vector fallback in rrule)
    A_lin = A_ns + (maximum(abs, eigvals(A_ns)) + 2.0) * I
    g7 = Zygote.gradient(A -> sum(abs2, linsolve(A, x0, zero(x0), GMRES(; krylovdim = 10, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))[1]), A_lin)
    @test all(isfinite, g7[1])
end
