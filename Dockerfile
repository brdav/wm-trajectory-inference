# Container image of the NATIX-Reality processing code: the GPU steps and the GPS/OSM map matching.
# The image holds the dependencies only; the code is imported from a checkout (PYTHONPATH), so it never goes stale.
#
#   podman build -t vggtslam_image .
#   enroot import -o vggtslam_image.sqsh podman://vggtslam_image
#
# Target hardware: NVIDIA GH200 (linux/aarch64, sm_90). The NVIDIA PyTorch base image provides CUDA and a
# CUDA-enabled torch for it (PyPI has no CUDA aarch64 torch wheel); everything else comes from pyproject.toml.
FROM nvcr.io/nvidia/pytorch:24.12-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="9.0+PTX" \
    UV_BREAK_SYSTEM_PACKAGES=1

# ffmpeg: frame extraction. osmium-tool: the `osmium` CLI that prepares the OSM extracts for the map images.
# cmake, make, g++, python3-dev: build OpenCV and map-matching-2 below. git, wget: fetch their sources.
# libgl1 and the X libraries: runtime dependencies of OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget ffmpeg osmium-tool \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        cmake make g++ python3-dev python-is-python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

# Python dependencies, read from pyproject.toml (extra "slam"). torch comes from the base image and OpenCV is built
# below, so the extras "torch" and "opencv" are not installed. Depth Anything 3 is installed without its dependencies
# because it requires pycolmap, which has no aarch64 wheel; depth_anything_3 imports pycolmap at load time but the
# COLMAP export is never used, so an empty placeholder module is enough.
COPY pyproject.toml /tmp/pyproject.toml
RUN uv pip install --system --no-cache -r /tmp/pyproject.toml --extra slam \
    && uv pip install --system --no-cache --no-deps depth-anything-3==0.1.1 \
    && python -c "import pathlib, site; m = pathlib.Path(site.getsitepackages()[0]) / 'pycolmap'; m.mkdir(exist_ok=True); (m / '__init__.py').write_text('# placeholder, see Dockerfile\\n')"

# OpenCV with CUDA, so that the keyframe selection of the visual odometry runs its optical flow on the GPU (the pip
# wheels are CPU-only). It is built after the pip install above on purpose: some dependencies pull in the opencv-python
# wheel, and the build overwrites its files. The source tree is removed afterwards.
ARG OPENCV_REF=4.10.0
RUN git clone --depth 1 --branch ${OPENCV_REF} https://github.com/opencv/opencv.git /opt/opencv-src \
    && git clone --depth 1 --branch ${OPENCV_REF} https://github.com/opencv/opencv_contrib.git /opt/opencv_contrib-src \
    && cd /opt/opencv-src \
    # Default (Unix Makefiles) generator, not -GNinja: ninja isn't pip-installed until the
    # map-matching-2 build below, and apt's cmake here is already new enough for OpenCV (unlike
    # map-matching-2, which specifically needs cmake>=4.2).
    && cmake \
        -DCMAKE_BUILD_TYPE=Release \
        -DOPENCV_EXTRA_MODULES_PATH=/opt/opencv_contrib-src/modules \
        -DWITH_CUDA=ON \
        -DCUDA_ARCH_BIN=9.0 \
        -DCUDA_ARCH_PTX=9.0 \
        -DENABLE_FAST_MATH=ON \
        -DCUDA_FAST_MATH=ON \
        -DWITH_CUBLAS=ON \
        -DWITH_CUDNN=OFF \
        -DOPENCV_DNN_CUDA=OFF \
        -DBUILD_opencv_cudaoptflow=ON \
        -DBUILD_opencv_cudaimgproc=ON \
        -DBUILD_opencv_cudaarithm=ON \
        -DBUILD_opencv_cudawarping=ON \
        -DBUILD_opencv_cudafilters=ON \
        -DBUILD_opencv_python3=ON \
        -DBUILD_opencv_python2=OFF \
        -DPYTHON3_EXECUTABLE=$(which python3) \
        -DPYTHON3_PACKAGES_PATH=$(python3 -c "import site; print(site.getsitepackages()[0])") \
        -DOPENCV_ENABLE_NONFREE=OFF \
        -DWITH_GTK=OFF \
        -DWITH_QT=OFF \
        -DBUILD_JAVA=OFF \
        -DBUILD_TESTS=OFF \
        -DBUILD_PERF_TESTS=OFF \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_DOCS=OFF \
        -DBUILD_opencv_apps=OFF \
        -DINSTALL_PYTHON_EXAMPLES=OFF \
        -B build \
    && cmake --build build --parallel "$(nproc)" --target install \
    && ldconfig \
    && cd / && rm -rf /opt/opencv-src /opt/opencv_contrib-src

# map-matching-2 (https://github.com/addy90/map-matching-2) snaps a GPS track onto the OSM road network; it has no
# Python bindings, natix_reality/ego/gps_osm/map_match.py calls the `map_matching_2` binary. Its CMake needs >= 4.2 and
# C++20 `std::format` (GCC 13+; the base image has 11), so a throwaway Miniforge supplies the compiler for this build.
# The binary only links against libc and libm; the build tree is removed afterwards. Its Boost build starts one job
# per core, which fails with "Too many open files" on machines with hundreds of cores, so the job count is set.
ARG BUILD_JOBS=64
ARG MM2_COMMIT=5ba4e3db6f12f16b23855ac4033558280a0cb27d
RUN pip install --no-cache-dir "cmake>=4.2" ninja \
    && wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p /tmp/miniforge3 \
    && rm /tmp/miniforge.sh \
    && /tmp/miniforge3/bin/conda create -n mm2build -c conda-forge gxx=13 gcc=13 -y -q \
    && git init -q /opt/map-matching-2 \
    && cd /opt/map-matching-2 \
    && git fetch -q --depth 1 https://github.com/addy90/map-matching-2.git ${MM2_COMMIT} \
    && git checkout -q FETCH_HEAD \
    && sed -i 's|COMMAND ${_b2} install|COMMAND ${_b2} -j'"${BUILD_JOBS}"' install|' external/boost/CMakeLists.txt \
    && grep -q -- "-j${BUILD_JOBS} install" external/boost/CMakeLists.txt \
    && CC=/tmp/miniforge3/envs/mm2build/bin/gcc CXX=/tmp/miniforge3/envs/mm2build/bin/g++ \
       cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -B build \
    && cmake --build build --parallel "${BUILD_JOBS}" --target install \
    && install -Dm755 run/gcc/release/bin/map_matching_2 /usr/local/bin/map_matching_2 \
    && cd / && rm -rf /opt/map-matching-2 /tmp/miniforge3

CMD ["/bin/bash"]
