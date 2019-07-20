## General

**TTV** is C++ tensor-vector multiplication *header-only library*.
It provides free C++ template functions for parallel computing the **mode-`q` tensor-times-vector product**, i.e. `c[i,...,j] = a[i,...,k,...,j] * b[k]` where `q` is the index position of `k`. Simple examples of tensor-vector multiplications are the inner-product `c = a[i] * b[i]` with `q=1` and the matrix-vector multiplication `c[i] = a[i,j] * b[j]` with `q=2`. 

The number of dimensions (order) `p` and the dimensions `n[r]` as well as a non-hierarchical storage format `pi` of the tensors `a` and `c` can be chosen at runtime. The library is an extension of the [boost/ublas](https://github.com/boostorg/ublas) tensor library containing the sequential version. 
Please note that in future, this library might be part of boost/ublas.
Implementation details and runtime behevior of the tensor-vector multiplication functions are described in the [research paper article](https://link.springer.com/chapter/10.1007/978-3-030-22734-0_3).

## Usage

### Installing OpenBLAS and OpenMP on Ubuntu 18.04

```bash
sudo apt install libopenblas-* libomp5*
```

### Clone from Github
```bash
git clone https://github.com/bassoy/ttv.git
cd ttv
```

### Compile and Execute Example Files

```sh
# -DUSE_OPENBLAS and -DUSE_INTELBLAS for fast execution
cd example
g++ -I../include/ -std=c++17 -Ofast interface1.cpp -o interface1 && ./interface1 
g++ -I../include/ -std=c++17 -Ofast interface2.cpp -o interface2 && ./interface2
g++ -I../include/ -std=c++17 -Ofast interface3.cpp -o interface2 && ./interface3
```

You can also have a look at the [test](https://github.com/bassoy/ttv/tree/master/test) directory which contains unit tests for almost every function in this repository.