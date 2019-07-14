**TTV** is C++ tensor-vector multiplication *header-only library*.
It provides free C++ functions for parallel computing the mode-`q` tensor-times-vector product `c[i,...,j] = a[i,...,k,...,j] * b[k]` where `q` is the index position of `k`.
Simple examples of tensor-vector multiplications are the inner-product `c = a[i] * b[i]` with `q=1` and the matrix-vector multiplication `c[i] = a[i,j] * b[j]` with `q=2`. 
The number of dimensions (order) `p` and the dimensions `n[r]` as well as a non-hierarchical storage format `pi` of the tensors `a` and `c` can be chosen at runtime.
The library is an extension of the [boost/ublas](https://github.com/boostorg/ublas) tensor library containing the sequential version. 
Please note that in future, this library might be part of boost/ublas.