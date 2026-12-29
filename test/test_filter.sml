(* test_filter.sml -- 1-D constant-position filter.

   With F = [1], Q = 0, H = [1], constant R, and a diffuse prior, the Kalman
   filter reduces to the running mean of the measurements, and its variance
   reduces toward R/n.  We feed a fixed list of measurements whose mean is
   exactly 5.0 and check that:
     - the estimate converges to the measurement mean,
     - the posterior variance shrinks (P_final << P_0), approaching R/n. *)

structure FilterTests =
struct
  open Support

  val measurements = [4.8, 5.2, 4.9, 5.1, 5.0, 4.7, 5.3, 5.0]   (* mean = 5.0 *)
  val n = length measurements

  val model : K.model =
    { f = M.fromRows [[1.0]]
    , b = M.fromRows [[0.0]]
    , q = M.fromRows [[0.0]]
    , h = M.fromRows [[1.0]]
    , r = M.fromRows [[1.0]] }

  val p0 = 1.0E6

  fun run () =
    let
      val init : K.state = { x = K.colVec [0.0], p = M.fromRows [[p0]] }
      val final =
        List.foldl (fn (z, st) => K.update model (K.colVec [z]) st) init measurements
      val estimate = head (#x final)
      val variance = at (#p final, 0, 0)

      val () = Harness.section "filter: constant-position -> measurement mean"
      val () = checkApproxTol 1E~3 "estimate converges to mean 5.0" (5.0, estimate)

      val () = Harness.section "filter: variance reduction"
      val () = Harness.check "posterior variance << prior" (variance < p0)
      val () = checkApproxTol 1E~3 "posterior variance ~ R/n = 1/8"
                 (1.0 / real n, variance)
      val () = Harness.check "posterior variance positive" (variance > 0.0)

      (* monotone decrease step by step *)
      val () = Harness.section "filter: monotone variance decrease"
      val seq =
        let
          fun go ([], st, acc) = List.rev (at (#p st, 0, 0) :: acc)
            | go (z :: zs, st, acc) =
                go (zs, K.update model (K.colVec [z]) st, at (#p st, 0, 0) :: acc)
        in go (measurements, init, []) end
      fun nonIncreasing (a :: b :: rest) = a >= b andalso nonIncreasing (b :: rest)
        | nonIncreasing _ = true
      val () = Harness.check "variance is non-increasing across steps"
                 (nonIncreasing seq)

      (* a prior so diffuse that the gain rounds to 1 *)
      val () = Harness.section "filter: very diffuse prior does not collapse"
      val wide =
        List.foldl (fn (z, st) => K.update model (K.colVec [z]) st)
          { x = K.colVec [0.0], p = M.fromRows [[1.0E16]] } [4.8, 5.2, 4.9, 5.1]
      val () = checkApprox "estimate = mean of 4 measurements" (5.0, head (#x wide))
      val () = checkApprox "variance = R/4" (0.25, at (#p wide, 0, 0))

      (* the same filter in other units: S far below 1E~9 *)
      val () = Harness.section "filter: small units"
      fun relTo (e, a) = Real.abs (e - a) <= 1E~9 * Real.abs e
      fun scaled (h, r) : K.model =
        { f = M.fromRows [[1.0]], b = M.fromRows [[0.0]], q = M.fromRows [[0.0]]
        , h = h, r = r }
      fun outcome f = f () handle M.Singular => (Real.posInf, Real.posInf)
      fun run1 (m, z, p) = outcome (fn () =>
        let val st = K.update m (K.colVec z) { x = K.colVec [0.0], p = M.fromRows [[p]] }
        in (head (#x st), at (#p st, 0, 0)) end)
      val one = M.fromRows [[1.0]]
      val two = M.fromRows [[1.0], [1.0]]
      fun diag2 (a, b) = M.fromRows [[a, 0.0], [0.0, b]]
      val (x1, p1) = run1 (scaled (one, M.fromRows [[1E~10]]), [1.0], 1E~10)
      val () = Harness.check "1 sensor, S = 2E~10: x = 0.5" (relTo (0.5, x1))
      val () = Harness.check "1 sensor, S = 2E~10: p = 5E~11" (relTo (5E~11, p1))
      val (x2, p2) = run1 (scaled (two, diag2 (1E~10, 1E~10)), [4.0, 6.0], 1E~10)
      val () = Harness.check "2 sensors: x = 10/3" (relTo (10.0 / 3.0, x2))
      val () = Harness.check "2 sensors: p = 1E~10/3" (relTo (1E~10 / 3.0, p2))
      (* one metre-scale and one micrometre-scale state in the same S *)
      val mixed = K.update
        { f = M.identity 2, b = M.zeros (2, 1), q = M.zeros (2, 2)
        , h = M.identity 2, r = diag2 (1E6, 1E~12) } (K.colVec [2.0, 1.0])
        { x = K.colVec [0.0, 0.0], p = diag2 (1E6, 1E~12) }
        handle M.Singular => { x = K.colVec [0.0, 0.0], p = M.zeros (2, 2) }
      val () = checkVec 1E~9 "mixed scales: x = [1, 0.5]" ([1.0, 0.5], K.toList (#x mixed))

      val () = Harness.section "filter: singular S is still rejected"
      fun singular name (m, z, p) =
        Harness.check name
          ((ignore (K.update m (K.colVec z) { x = K.colVec [0.0], p = M.fromRows [[p]] }); false)
           handle M.Singular => true)
      val () = singular "S = 0" (scaled (one, M.fromRows [[0.0]]), [1.0], 0.0)
      val () = singular "two noiseless sensors on one state"
                 (scaled (M.fromRows [[1.0], [3.0]], diag2 (0.0, 0.0)), [1.0, 3.0], 0.1)

      (* m = 2 with correlated noise: x and P from the information form,
         P^-1 = P0^-1 + H^T R^-1 H, P^-1 x = H^T R^-1 z with x0 = 0. *)
      val () = Harness.section "filter: correlated 2-sensor update"
      val corr = K.update
        { f = M.identity 2, b = M.zeros (2, 1), q = M.zeros (2, 2)
        , h = M.fromRows [[1.0, 1.0], [0.0, 2.0]]
        , r = M.fromRows [[2.0, 1.0], [1.0, 2.0]] } (K.colVec [3.0, 4.0])
        { x = K.colVec [0.0, 0.0], p = M.identity 2 }
      val () = checkVec 1E~9 "x = [2/5, 4/3]" ([0.4, 4.0 / 3.0], K.toList (#x corr))
      val () = checkVec 1E~9 "P = [[3/5, 0], [0, 1/3]]"
                 ([0.6, 0.0, 0.0, 1.0 / 3.0], List.concat (M.toRows (#p corr)))
    in
      ()
    end
end
