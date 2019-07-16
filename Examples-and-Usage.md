## Examples 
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

## Tests