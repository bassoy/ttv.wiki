## General Appraoch of the Implementation
All function implementations are based on the Loops-Over-GEMM (LOG) approach and utilize high-performance `GEMV` or `DOT` routines of high-performance `BLAS` such as OpenBLAS or Intel MKL without transposing the tensor.
No auxiliary memory is needed.
Implementation details and runtime behevior of the tensor-vector multiplication functions are described in the [research paper article](https://link.springer.com/chapter/10.1007/978-3-030-22734-0_3).

## Interface
Interfaces of the high-performance tensor-times-vector functions are

```cpp
template <class value_t>
void tensor_times_vector_|opt|(
  size_t const q, size_t const p,
  value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
  value_t const*const b, size_t const*const nb,
  value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
  )
```

where 
* `p` is the order of the tensor `a`,
* `q` is the contraction mode with `1<=q<=p`,
* `a` points to the contiguously stored input tensor,
* `na` points to the shape tuple of `a` with `na[r]>=1`,
* `wa` points to the stride tuple of `a` which is computed w.r.t `na` and `pia`
* `pia` points to the layout (permutation) tuple of `a`
* `b` points to the contiguously stored input vector of length `nb[0]`,
* `nb` points to the shape tuple of `b` with `nb[0]>=1`,
* `c` points to the contiguously stored output tensor,
* `nc` points to the shape tuple of `c` with `nc[r]>=1`,
* `wc` points to the stride tuple of `c` which is computed w.r.t `nc` and `pic`
* `pic` points to the layout (permutation) tuple of `c`

There are auxiliary functions to compute shape, stride and layout tuples.

## Usage

### Preparation (Ubuntu 18.04 with OpenBLAS and OpenMP)

```bash
sudo apt install libopenblas-* libomp5*
```

### Clone from Github
```bash
git clone https://github.com/bassoy/ttv.git
cd ttv
```

### Create an Example File

```bash
mkdir example && cd example
touch main.cpp
```

```cpp

/*main.cpp*/

#include <tlib/ttv.h>

#include <vector>
#include <numeric>
#include <iostream>

int main()
{
  using value_t    = float;
  using size_t     = std::size_t;
  using tensor_t   = std::vector<value_t>;     // or std::array<value_t,N>
  using vector_t   = std::vector<size_t>;
  using iterator_t = std::ostream_iterator<value_t>;

  auto na = vector_t{4,3,2};
  auto nb = vector_t{3};
  auto nc = vector_t{4,2};  // also: auto nc = tlib::detail::generate_output_shape(na,2); 

  auto a  = tensor_t(4*3*2,0.0f); 
  auto b  = tensor_t(3    ,1.0f);
  auto c1 = tensor_t(4*2  ,0.0f);
  auto c2 = tensor_t(4*2  ,0.0f);

  auto pia = vector_t{1,2,3}; // also: auto pia = tlib::detail::generate_first_order_layout(3,2); 
  auto pic = vector_t{1,2};   // also: auto pic = tlib::detail::generate_output_layout(pia,2); 
  
  auto wa = vector_t{1,4,12}; // also: auto wa = tlib::detail::generate_strides(na,pia); 
  auto wc = vector_t{1,4};    // also: auto wa = tlib::detail::generate_strides(nc,pic); 

  auto p = size_t{3ul};
  auto q = size_t{2ul};

  std::iota(a.begin(),a.end(),value_t{1});
  
  std::cout << "a="; std::copy(a.begin(), a.end(), iterator_t(std::cout, " ")); std::cout << std::endl;
  std::cout << "b="; std::copy(b.begin(), b.end(), iterator_t(std::cout, " ")); std::cout << std::endl;

/*
  a = 
  { 1  5  9  | 13 17 21
    2  6 10  | 14 18 22
    3  7 11  | 15 19 23
    4  8 12  | 16 20 24 };

  b = { 1 1 1 } ;
*/


  tlib::tensor_times_vector_large_block(
  	q, p,
  	a. data(), na.data(), wa.data(), pia.data(),
  	b. data(), nb.data(),
  	c1.data(), nc.data(), wc.data(), pic.data()  );
  	
  tlib::tensor_times_vector_small_block_parallel_blas_3(
  	q, p, 
  	a. data(), na.data(), wa.data(), pia.data(),
  	b. data(), nb.data(),
  	c2.data(), nc.data(), wc.data(), pic.data()  );
 
  std::cout << "c1 = [ "; std::copy(c1.begin(), c1.end(), iterator_t(std::cout, " ")); std::cout << " ];" << std::endl;
  std::cout << "c2 = [ "; std::copy(c2.begin(), c2.end(), iterator_t(std::cout, " ")); std::cout << " ];" << std::endl;

/*
  c = 
  { 1+5+ 9 | 13+17+21
    2+6+10 | 14+18+22
    3+7+11 | 15+19+23
    4+8+12 | 16+20+24 };
*/
}
```

### Compile and Execute the Example File

```bash
CC="g++"; 
INCLUDE_DIR="../include/"; 
FLAGS="-std=c++17 -Ofast" # include either -DUSE_OPENBLAS or -DUSE_INTELBLAS for fast execution
${CC} -I${INCLUDE_DIR} ${FLAGS} main.cpp -o main && ./main
```

You can also have a look at the test folder which contains unit tests for almost every function in this repository.