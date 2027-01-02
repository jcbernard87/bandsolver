! The library runs its loops down columns; this file keeps the archival row-wise loops and checks
! that both give the same bits with gfortran. Other compilers may vectorise/contract the two loop
! forms differently; there the requirement is agreement to a few ulp.
program test_kernel_reference
    use, intrinsic :: iso_fortran_env, only: compiler_version
    use band_test_utils
    use bandsolver_kernel
    implicit none
    integer, parameter :: ns(6) = [1, 2, 3, 4, 7, 12], njs(4) = [3, 4, 50, 300]
    double precision, allocatable :: A(:,:,:), B(:,:,:), D(:,:,:), G(:,:), X(:,:), Y(:,:), d1(:,:), d2(:,:)
    integer :: in, ij, xy, n, nj, s1, s2, mismatches, cases
    double precision :: r1, r2, maxrel
    logical :: gnu

    gnu = index(compiler_version(), "GCC") > 0
    call seed_rng(77)
    mismatches = 0; cases = 0; maxrel = 0
    do in = 1, size(ns)
    do ij = 1, size(njs)
    do xy = 0, 1
        n = ns(in); nj = njs(ij)
        allocate(A(n,n,nj), B(n,n,nj), D(n,n,nj), G(n,nj), X(n,n), Y(n,n), d1(n,nj), d2(n,nj))
        call random_system(n, nj, A, B, D, G, X, Y, xy == 1)
        call reference_solve(n, nj, A, B, D, G, X, Y, d1, s1, r1)
        call band_solve(n, nj, A, B, D, G, d2, s2, X=X, Y=Y, min_rel_pivot=r2)
        cases = cases + 1
        if (s1 /= BAND_OK .or. s2 /= BAND_OK .or. any(d1 /= d2) .or. r1 /= r2) mismatches = mismatches + 1
        maxrel = max(maxrel, maxval(abs(d1 - d2)) / maxval(abs(d1)))
        deallocate(A, B, D, G, X, Y, d1, d2)
    end do
    end do
    end do
    print '(a,i0,a,i0,a,es9.2,2a)', 'library vs reference loops: bitwise mismatches ', mismatches, ' of ', cases, &
        '; max relative difference ', maxrel, '; compiler: ', trim(compiler_version())
    if (gnu) then
        call check(mismatches == 0, 'library is bit-identical to the reference loops (gfortran)')
    else
        call check(maxrel <= 16*epsilon(1.d0), 'library agrees with the reference loops to rounding (non-GNU compiler)')
    end if

    if (n_failures > 0) error stop 1

contains

    !> band_solve with partial pivoting, in the archival loop order.
    subroutine reference_solve(n, nj, A, B, D, G, X, Y, dc, status, min_rel)
        integer, intent(in) :: n, nj
        double precision, intent(in) :: A(n,n,nj), B(n,n,nj), D(n,n,nj), G(n,nj), X(n,n), Y(n,n)
        double precision, intent(out) :: dc(n,nj), min_rel
        integer, intent(out) :: status
        double precision :: E(n,n+1,nj), R(n,2*n+1), Xp(n,n), Am(n,n), Bm(n,n), Gm(n)
        integer :: i, j, k, l, m, np1

        np1 = n + 1
        min_rel = huge(1.d0)
        Bm = B(:,:,1)
        R(:,1:n) = D(:,:,1); R(:,n+1:2*n) = X; R(:,2*n+1) = G(:,1)
        call reference_block_solve(n, 2*n+1, Bm, R, status, min_rel)
        if (status /= BAND_OK) return
        E(:,np1,1) = R(:,2*n+1)
        E(:,1:n,1) = -R(:,1:n)
        Xp = -R(:,n+1:2*n)
        do j = 2, nj
            Am = A(:,:,j); Bm = B(:,:,j); Gm = G(:,j)
            R(:,1:n) = D(:,:,j)
            do i = 1, n
                do k = 1, n
                    do l = 1, n
                        if (j == 2) R(i,k) = R(i,k) + Am(i,l)*Xp(l,k)
                    end do
                end do
            end do
            if (j == nj) then
                do i = 1, n
                    do l = 1, n
                        Gm(i) = Gm(i) - Y(i,l)*E(l,np1,j-2)
                        do m = 1, n
                            Am(i,l) = Am(i,l) + Y(i,m)*E(m,l,j-2)
                            if (nj == 3) Bm(i,l) = Bm(i,l) + Y(i,m)*Xp(m,l)
                        end do
                    end do
                end do
            end if
            do i = 1, n
                R(i,np1) = -Gm(i)
                do l = 1, n
                    R(i,np1) = R(i,np1) + Am(i,l)*E(l,np1,j-1)
                    do k = 1, n
                        Bm(i,k) = Bm(i,k) + Am(i,l)*E(l,k,j-1)
                    end do
                end do
            end do
            call reference_block_solve(n, np1, Bm, R(:,1:np1), status, min_rel)
            if (status /= BAND_OK) return
            E(:,:,j) = -R(:,1:np1)
        end do
        dc(:,nj) = E(:,np1,nj)
        do j = nj - 1, 1, -1
            do k = 1, n
                dc(k,j) = E(k,np1,j)
                do l = 1, n
                    dc(k,j) = dc(k,j) + E(k,l,j)*dc(l,j+1)
                end do
            end do
        end do
        do l = 1, n
            do k = 1, n
                dc(k,1) = dc(k,1) + Xp(k,l)*dc(l,3)
            end do
        end do
    end subroutine reference_solve

    !> Gauss-Jordan elimination with row partial pivoting, row by row; R becomes Bm^{-1} R.
    subroutine reference_block_solve(n, m, Bm, R, status, min_rel)
        integer, intent(in) :: n, m
        double precision, intent(inout) :: Bm(n,n), R(n,m), min_rel
        integer, intent(out) :: status
        double precision :: bscale, f, s
        integer :: k, p, i, c

        bscale = maxval(abs(Bm))
        status = BAND_SINGULAR
        do k = 1, n
            p = k
            do i = k + 1, n
                if (abs(Bm(i,k)) > abs(Bm(p,k))) p = i
            end do
            if (abs(Bm(p,k)) <= n*epsilon(1.d0)*bscale) return
            min_rel = min(min_rel, abs(Bm(p,k))/bscale)
            do c = 1, n
                s = Bm(k,c); Bm(k,c) = Bm(p,c); Bm(p,c) = s
            end do
            do c = 1, m
                s = R(k,c); R(k,c) = R(p,c); R(p,c) = s
            end do
            f = 1.d0/Bm(k,k)
            do c = k, n
                Bm(k,c) = Bm(k,c)*f
            end do
            do c = 1, m
                R(k,c) = R(k,c)*f
            end do
            do i = 1, n
                if (i == k) cycle
                f = Bm(i,k)
                do c = k, n
                    Bm(i,c) = Bm(i,c) - f*Bm(k,c)
                end do
                do c = 1, m
                    R(i,c) = R(i,c) - f*R(k,c)
                end do
            end do
        end do
        status = BAND_OK
    end subroutine reference_block_solve
end program test_kernel_reference
