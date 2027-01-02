!> Newman BAND block solver (Electrochemical Systems, Appendix C), library form.
!>
!> Solves, for dc(n,nj) with nj >= 3,
!>   j = 1:      B_1 dc_1 + D_1 dc_2 + X dc_3                  = G_1
!>   1<j<nj:     A_j dc_{j-1} + B_j dc_j + D_j dc_{j+1}         = G_j
!>   j = nj:     Y dc_{nj-2} + A_nj dc_{nj-1} + B_nj dc_nj      = G_nj
!> by the Appendix C forward elimination dc_j = E_j dc_{j+1} + e_j and back substitution.
!> Loop and accumulation order follow the archival BAND/MATINV so that PIVOT_LEGACY
!> reproduces the historical results; see docs/math.md for the known differences.
module bandsolver_kernel
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    private

    integer, parameter, public :: BAND_OK = 0
    integer, parameter, public :: BAND_SINGULAR = 1
    integer, parameter, public :: BAND_INVALID_ARGUMENT = 2
    integer, parameter, public :: BAND_NOT_CONVERGED = 3
    integer, parameter, public :: BAND_NON_FINITE = 4
    integer, parameter, public :: BAND_CALLBACK_ERROR = 5

    integer, parameter, public :: PIVOT_PARTIAL = 0  !< row partial pivoting (default)
    integer, parameter, public :: PIVOT_LEGACY = 1   !< archival MATINV pivot heuristic

    !> When a pivot block counts as singular.
    !> RELATIVE (default): a chosen pivot with |pivot| <= n*epsilon*max|block|.
    !> EXACT: only an exactly zero pivot (no nonzero entry left), as in the archival MATINV.
    !> EXACT with PIVOT_LEGACY reproduces the archival kernel on nearly singular blocks too.
    integer, parameter, public :: SINGULAR_RELATIVE = 0
    integer, parameter, public :: SINGULAR_EXACT = 1

    !> Partial pivoting eliminates whole columns at once from this block size on. Smaller blocks
    !> are faster with scalar loops; the results are identical.
    integer, parameter :: COLUMNS_MIN_N = 4

    public :: band_solve, block_solve, gemm_add, gemv_add, gemv_sub

contains

    !> Solve the Appendix C block system. Inputs are not modified.
    !> status: BAND_OK, BAND_SINGULAR (fail_node set), BAND_NON_FINITE, BAND_INVALID_ARGUMENT.
    !> min_rel_pivot: smallest |pivot| / max|block entry| over all node factorizations.
    subroutine band_solve(n, nj, A, B, D, G, dc, status, X, Y, pivot, fail_node, min_rel_pivot, singular)
        integer, intent(in) :: n, nj
        real(dp), intent(in) :: A(n,n,nj), B(n,n,nj), D(n,n,nj), G(n,nj)
        real(dp), intent(out) :: dc(n,nj)
        integer, intent(out) :: status
        real(dp), intent(in), optional :: X(n,n), Y(n,n)
        integer, intent(in), optional :: pivot
        integer, intent(out), optional :: fail_node
        real(dp), intent(out), optional :: min_rel_pivot
        integer, intent(in), optional :: singular

        real(dp), allocatable :: E(:,:,:), R(:,:)
        real(dp) :: Xp(n,n), Yw(n,n), Am(n,n), Bm(n,n), Gm(n), rel
        integer :: piv, j, np1, sing
        logical :: exact

        if (present(fail_node)) fail_node = 0
        if (present(min_rel_pivot)) min_rel_pivot = huge(1.0_dp)
        piv = PIVOT_PARTIAL
        if (present(pivot)) piv = pivot
        sing = SINGULAR_RELATIVE
        if (present(singular)) sing = singular
        ! Validate before touching dc: with invalid sizes its extent is not trustworthy.
        if (n < 1 .or. nj < 3 .or. (piv /= PIVOT_PARTIAL .and. piv /= PIVOT_LEGACY) &
            .or. (sing /= SINGULAR_RELATIVE .and. sing /= SINGULAR_EXACT)) then
            status = BAND_INVALID_ARGUMENT
            return
        end if
        dc = 0
        Xp = 0; Yw = 0
        if (present(X)) Xp = X
        if (present(Y)) Yw = Y
        if (.not. (all(ieee_is_finite(A)) .and. all(ieee_is_finite(B)) .and. all(ieee_is_finite(D)) &
                   .and. all(ieee_is_finite(G)) .and. all(ieee_is_finite(Xp)) .and. all(ieee_is_finite(Yw)))) then
            status = BAND_NON_FINITE
            return
        end if

        np1 = n + 1
        exact = sing == SINGULAR_EXACT
        allocate(E(n,np1,nj), R(n,2*n+1))

        ! Node 1: B_1 [S_D | S_X | s_G] = [D_1 | X | G_1]
        Bm = B(:,:,1)
        R(:,1:n) = D(:,:,1)
        R(:,n+1:2*n) = Xp
        R(:,2*n+1) = G(:,1)
        call block_solve(n, 2*n+1, Bm, R, piv, status, rel, exact)
        if (.not. node_ok(1)) return
        E(:,np1,1) = R(:,2*n+1)
        E(:,1:n,1) = -R(:,1:n)
        Xp = -R(:,n+1:2*n)

        do j = 2, nj
            Am = A(:,:,j)
            Bm = B(:,:,j)
            Gm = G(:,j)
            R(:,1:n) = D(:,:,j)
            if (j == 2) call gemm_add(n, Am, Xp, R(:,1:n))      ! node 1's X term: D_2 += A_2 X'
            if (j == nj) then
                ! Eliminate Y dc_{nj-2} using dc_{nj-2} = E dc_{nj-1} + e (+ X' dc_3 if nj-2 = 1).
                call gemv_sub(n, Yw, E(:,np1,j-2), Gm)
                call gemm_add(n, Yw, E(:,1:n,j-2), Am)
                ! Not in the archival kernel: node 1's X' dc_3 term lands on dc_nj itself.
                if (nj == 3) call gemm_add(n, Yw, Xp, Bm)
            end if
            R(:,np1) = -Gm
            call gemv_add(n, Am, E(:,np1,j-1), R(:,np1))
            call gemm_add(n, Am, E(:,1:n,j-1), Bm)
            call block_solve(n, np1, Bm, R(:,1:np1), piv, status, rel, exact)
            if (.not. node_ok(j)) return
            E(:,:,j) = -R(:,1:np1)
        end do

        ! Back substitution.
        dc(:,nj) = E(:,np1,nj)
        do j = nj - 1, 1, -1
            dc(:,j) = E(:,np1,j)
            call gemv_add(n, E(:,1:n,j), dc(:,j+1), dc(:,j))
        end do
        call gemv_add(n, Xp, dc(:,3), dc(:,1))

        if (.not. all(ieee_is_finite(dc))) then
            status = BAND_NON_FINITE
        else
            status = BAND_OK
        end if

    contains

        logical function node_ok(jnode)
            integer, intent(in) :: jnode
            node_ok = status == BAND_OK
            if (node_ok) then
                if (present(min_rel_pivot)) min_rel_pivot = min(min_rel_pivot, rel)
            else
                if (present(fail_node)) fail_node = jnode
                dc = 0
            end if
        end function node_ok

    end subroutine band_solve

    !> C += A B. Each entry adds its terms in the order l = 1..n, as the archival loops do, so the
    !> results agree with them bit for bit; the inner operations run down columns.
    pure subroutine gemm_add(n, A, B, C)
        integer, intent(in) :: n
        real(dp), intent(in) :: A(n,n), B(n,n)
        real(dp), intent(inout) :: C(n,n)
        integer :: k, l
        do k = 1, n
            do l = 1, n
                C(:,k) = C(:,k) + A(:,l)*B(l,k)
            end do
        end do
    end subroutine gemm_add

    !> y += A x, in the same order.
    pure subroutine gemv_add(n, A, x, y)
        integer, intent(in) :: n
        real(dp), intent(in) :: A(n,n), x(n)
        real(dp), intent(inout) :: y(n)
        integer :: l
        do l = 1, n
            y = y + A(:,l)*x(l)
        end do
    end subroutine gemv_add

    !> y -= A x, in the same order.
    pure subroutine gemv_sub(n, A, x, y)
        integer, intent(in) :: n
        real(dp), intent(in) :: A(n,n), x(n)
        real(dp), intent(inout) :: y(n)
        integer :: l
        do l = 1, n
            y = y - A(:,l)*x(l)
        end do
    end subroutine gemv_sub

    !> Solve Bm * S = R in place (R becomes S; Bm is destroyed) for an n x n block
    !> with m right-hand sides. status = BAND_SINGULAR when a chosen pivot satisfies
    !> |pivot| <= n*epsilon*max|Bm| (numerically rank deficient). The archival MATINV has
    !> no such threshold; results are identical whenever the threshold is not triggered.
    !> With exact = .true. only an exactly zero pivot counts (SINGULAR_EXACT).
    !> rel = min |pivot| / max|Bm| (1 for a perfectly scaled diagonal block).
    subroutine block_solve(n, m, Bm, R, pivot, status, rel, exact)
        integer, intent(in) :: n, m, pivot
        real(dp), intent(inout) :: Bm(n,n), R(n,m)
        integer, intent(out) :: status
        real(dp), intent(out) :: rel
        logical, intent(in), optional :: exact
        real(dp) :: tol
        tol = n*epsilon(1.0_dp)
        if (present(exact)) then
            if (exact) tol = 0
        end if
        if (pivot == PIVOT_LEGACY) then
            call solve_legacy(n, m, Bm, R, status, rel, tol)
        else if (n >= COLUMNS_MIN_N) then
            call solve_partial_columns(n, m, Bm, R, status, rel, tol)
        else
            call solve_partial(n, m, Bm, R, status, rel, tol)
        end if
    end subroutine block_solve

    !> max |Bm| without array temporaries.
    pure real(dp) function max_abs(n, Bm) result(v)
        integer, intent(in) :: n
        real(dp), intent(in) :: Bm(n,n)
        integer :: i, k
        v = 0
        do k = 1, n
            do i = 1, n
                v = max(v, abs(Bm(i,k)))
            end do
        end do
    end function max_abs

    !> First row p in k..n maximising |Bm(p,k)| (same choice as maxloc).
    pure integer function pivot_row(n, Bm, k) result(p)
        integer, intent(in) :: n, k
        real(dp), intent(in) :: Bm(n,n)
        integer :: i
        p = k
        do i = k + 1, n
            if (abs(Bm(i,k)) > abs(Bm(p,k))) p = i
        end do
    end function pivot_row

    !> Gauss-Jordan elimination with row partial pivoting.
    subroutine solve_partial(n, m, Bm, R, status, rel, tol)
        integer, intent(in) :: n, m
        real(dp), intent(inout) :: Bm(n,n), R(n,m)
        integer, intent(out) :: status
        real(dp), intent(out) :: rel
        real(dp), intent(in) :: tol     !< singular when |pivot| <= tol*max|Bm|
        real(dp) :: bscale, f, s
        integer :: k, p, i, c

        bscale = max_abs(n, Bm)
        rel = huge(1.0_dp)
        status = BAND_SINGULAR
        if (bscale == 0) return
        do k = 1, n
            p = pivot_row(n, Bm, k)
            if (abs(Bm(p,k)) <= tol*bscale) return
            rel = min(rel, abs(Bm(p,k))/bscale)
            if (p /= k) then
                do c = 1, n
                    s = Bm(k,c); Bm(k,c) = Bm(p,c); Bm(p,c) = s
                end do
                do c = 1, m
                    s = R(k,c); R(k,c) = R(p,c); R(p,c) = s
                end do
            end if
            f = 1.0_dp/Bm(k,k)
            do c = k, n
                Bm(k,c) = Bm(k,c)*f
            end do
            do c = 1, m
                R(k,c) = R(k,c)*f
            end do
            do i = 1, n
                if (i == k) cycle
                f = Bm(i,k)
                if (f == 0) cycle
                do c = k, n
                    Bm(i,c) = Bm(i,c) - f*Bm(k,c)
                end do
                do c = 1, m
                    R(i,c) = R(i,c) - f*R(k,c)
                end do
            end do
        end do
        status = BAND_OK
    end subroutine solve_partial

    !> Same elimination as solve_partial, organised by columns: the multipliers of pivot
    !> column k are captured first, then every column is updated as one contiguous vector
    !> operation. Each entry receives the same single update per pivot step, so results are
    !> bit-identical to solve_partial.
    subroutine solve_partial_columns(n, m, Bm, R, status, rel, tol)
        integer, intent(in) :: n, m
        real(dp), intent(inout) :: Bm(n,n), R(n,m)
        integer, intent(out) :: status
        real(dp), intent(out) :: rel
        real(dp), intent(in) :: tol
        real(dp) :: bscale, f, mult(n), rowB(n), rowR(m)
        integer :: k, p, c

        bscale = max_abs(n, Bm)
        rel = huge(1.0_dp)
        status = BAND_SINGULAR
        if (bscale == 0) return
        do k = 1, n
            p = pivot_row(n, Bm, k)
            if (abs(Bm(p,k)) <= tol*bscale) return
            rel = min(rel, abs(Bm(p,k))/bscale)
            if (p /= k) then
                rowB = Bm(k,:); Bm(k,:) = Bm(p,:); Bm(p,:) = rowB
                rowR = R(k,:);  R(k,:) = R(p,:);   R(p,:) = rowR
            end if
            f = 1.0_dp/Bm(k,k)
            Bm(k,k:n) = Bm(k,k:n)*f
            R(k,:) = R(k,:)*f
            mult = Bm(:,k)
            mult(k) = 0
            do c = k, n
                Bm(:,c) = Bm(:,c) - mult*Bm(k,c)
            end do
            do c = 1, m
                R(:,c) = R(:,c) - mult*R(k,c)
            end do
        end do
        status = BAND_OK
    end subroutine solve_partial_columns

    !> Archival MATINV (Appendix C.4): for each unused row, find its largest (btry) and
    !> second-largest (bnext) entries among unused columns; pivot on the row with the
    !> smallest bnext/btry ratio, swap that row into the pivot column's position, and
    !> Gauss-Jordan eliminate. Operation order is kept for bitwise agreement.
    !> Differences: reports BAND_SINGULAR (instead of printing DETERM=0 and continuing)
    !> when no nonzero entry remains among unused rows/columns or, unless tol = 0
    !> (SINGULAR_EXACT), the pivot is below the relative threshold documented in block_solve.
    subroutine solve_legacy(n, m, Bm, R, status, rel, tol)
        integer, intent(in) :: n, m
        real(dp), intent(inout) :: Bm(n,n), R(n,m)
        integer, intent(out) :: status
        real(dp), intent(out) :: rel
        real(dp), intent(in) :: tol
        ! 1.1 is a default-real literal in the archival source; keep its exact value.
        real(dp), parameter :: bmax0 = real(1.1, dp)
        logical :: used(n), found
        real(dp) :: bmax, bnext, btry, f, save, bscale
        integer :: nn, i, j, k, jc, irow, jcol

        bscale = maxval(abs(Bm))
        rel = huge(1.0_dp)
        status = BAND_SINGULAR
        used = .false.
        irow = 0; jcol = 0
        do nn = 1, n
            bmax = bmax0
            found = .false.
            do i = 1, n
                if (used(i)) cycle
                bnext = 0
                btry = 0
                do j = 1, n
                    if (used(j)) cycle
                    if (abs(Bm(i,j)) <= bnext) cycle
                    bnext = abs(Bm(i,j))
                    if (bnext <= btry) cycle
                    bnext = btry
                    btry = abs(Bm(i,j))
                    jc = j
                    found = .true.
                end do
                if (bnext >= bmax*btry) cycle
                bmax = bnext/btry
                irow = i
                jcol = jc
            end do
            if (.not. found) return
            used(jcol) = .true.
            if (jcol /= irow) then
                do j = 1, n
                    save = Bm(irow,j); Bm(irow,j) = Bm(jcol,j); Bm(jcol,j) = save
                end do
                do k = 1, m
                    save = R(irow,k); R(irow,k) = R(jcol,k); R(jcol,k) = save
                end do
            end if
            if (abs(Bm(jcol,jcol)) <= tol*bscale) return
            rel = min(rel, abs(Bm(jcol,jcol))/bscale)
            f = 1.0_dp/Bm(jcol,jcol)
            do j = 1, n
                Bm(jcol,j) = Bm(jcol,j)*f
            end do
            do k = 1, m
                R(jcol,k) = R(jcol,k)*f
            end do
            do i = 1, n
                if (i == jcol) cycle
                f = Bm(i,jcol)
                do j = 1, n
                    Bm(i,j) = Bm(i,j) - f*Bm(jcol,j)
                end do
                do k = 1, m
                    R(i,k) = R(i,k) - f*R(jcol,k)
                end do
            end do
        end do
        status = BAND_OK
    end subroutine solve_legacy

end module bandsolver_kernel
