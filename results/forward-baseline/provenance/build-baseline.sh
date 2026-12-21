set -e
source scripts/env.sh
set -o pipefail
cmake -B build-baseline -S . -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-DDEBUG=1 -DCMAKE_CUDA_FLAGS=-DDEBUG=1 -DDEBUG=OFF
cmake --build build-baseline -j 8 --target gf_preprocess gf_solver_elastic_cuda gf_solver_viscoelastic_cuda
