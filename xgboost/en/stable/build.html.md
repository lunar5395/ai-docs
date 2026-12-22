# Building From Source

This page gives instructions on how to build and install XGBoost from the source code on
various systems.  If the instructions do not work for you, please feel free to ask
questions at [GitHub](https://github.com/dmlc/xgboost/issues).

#### NOTE
Pre-built binary is available: now with GPU support

Consider installing XGBoost from a pre-built binary, to avoid the trouble of building XGBoost from the source.  Checkout [Installation Guide](install.html.md).

> ##### Contents
> 
> * [Obtaining the Source Code](#obtaining-the-source-code)
> * [Building the Shared Library](#building-the-shared-library)
>   * [Running CMake and build](#running-cmake-and-build)
>   * [Building with GPU support](#building-with-gpu-support)
> * [Building Python Package from Source](#building-python-package-from-source)
> * [Building R Package From Source](#building-r-package-from-source)
>   * [Installing the development version](#installing-the-development-version)
>   * [Building R package with GPU support (Linux)](#building-r-package-with-gpu-support-linux)
> * [Building JVM Packages](#building-jvm-packages)
>   * [Additional System-dependent Features](#additional-system-dependent-features)
> * [Building the Documentation](#building-the-documentation)

<a id="get-source"></a>

## Obtaining the Source Code

To obtain the development repository of XGBoost, one needs to use `git`. XGBoost uses
Git submodules to manage dependencies. So when you clone the repo, remember to specify
`--recursive` option:

> ```bash
> git clone --recursive https://github.com/dmlc/xgboost
> ```

<a id="build-shared-lib"></a>

## Building the Shared Library

This section describes the procedure to build the shared library and CLI interface
independently. For building language specific package, see corresponding sections in this
document.

- On Linux and other UNIX-like systems, the target library is `libxgboost.so`
- On MacOS, the target library is `libxgboost.dylib`
- On Windows the target library is `xgboost.dll`

This shared library is used by different language bindings (with some additions depending
on the binding you choose).  The minimal building requirement is

- A recent C++ compiler supporting C++17. We use gcc, clang, and MSVC for daily
  testing. Mingw is only used for the R package and has limited features.
- CMake 3.18 or higher.

For a list of CMake options like GPU support, see `#-- Options` in CMakeLists.txt on top
level of source tree. We use `ninja` for build in this document, specified via the CMake
flag `-GNinja`. If you prefer other build tools like `make` or `Visual Studio 17
2022`, please change the corresponding CMake flags. Consult the [CMake generator](https://cmake.org/cmake/help/latest/manual/cmake-generators.7.html) document when
needed.

<a id="running-cmake-and-build"></a>

### Running CMake and build

After obtaining the source code, one builds XGBoost by running CMake:

```bash
cd xgboost
cmake -B build -S . -DCMAKE_BUILD_TYPE=RelWithDebInfo -GNinja
cd build && ninja
```

The same command applies for both Unix-like systems and Windows. After running the
build, one should see a shared object under the `xgboost/lib` directory.

- Building on macOS

  XGBoost uses the built-in thread pool for parallel execution instead of OpenMP: `-DUSE_OPENMP=OFF -DUSE_THREADPOOL=ON`.
- Visual Studio

  The latest Visual Studio has builtin support for CMake projects. If you prefer using an
  IDE over the command line, you can use the `open with visual studio` option in the
  right-click menu under the `xgboost` source directory. Consult the VS [document](https://learn.microsoft.com/en-us/cpp/build/cmake-projects-in-visual-studio?view=msvc-170)
  for more info.

<a id="build-gpu-support"></a>

### Building with GPU support

XGBoost can be built with GPU support for both Linux and Windows using CMake.

An up-to-date version of the CUDA toolkit is required.

#### NOTE
Checking your compiler version

CUDA is really picky about supported compilers, a table for the compatible compilers
for the latest CUDA version on Linux can be seen [here](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).

Some distros package a compatible `gcc` version with CUDA. If you run into compiler
errors with `nvcc`, try specifying the correct compiler with
`-DCMAKE_CXX_COMPILER=/path/to/correct/g++ -DCMAKE_C_COMPILER=/path/to/correct/gcc`. On
Arch Linux, for example, both binaries can be found under `/opt/cuda/bin/`. In addition,
the `CMAKE_CUDA_HOST_COMPILER` parameter can be useful.

From the command line on Linux starting from the XGBoost directory, add the `USE_CUDA`
flag:

```bash
cmake -B build -S . -DUSE_CUDA=ON -GNinja
cd build && ninja
```

To speed up compilation, the compute version specific to your GPU could be passed to cmake
as, e.g., `-DCMAKE_CUDA_ARCHITECTURES=75`. A quick explanation and numbers for some
architectures can be found [in this page](https://developer.nvidia.com/cuda-gpus).

- Faster distributed GPU training with NCCL

  By default, distributed GPU training is enabled with the option
  `USE_NCCL=ON`. Distributed GPU training depends on NCCL2, available at [this link](https://developer.nvidia.com/nccl). Since NCCL2 is only available for Linux machines,
  **Distributed GPU training is available only for Linux**.
  ```bash
  cmake -B build -S . -DUSE_CUDA=ON -DUSE_NCCL=ON -DNCCL_ROOT=/path/to/nccl2 -GNinja
  cd build && ninja
  ```

  Some additional flags are available for NCCL, `BUILD_WITH_SHARED_NCCL` enables
  building XGBoost with NCCL as a shared library, while `USE_DLOPEN_NCCL` enables
  XGBoost to load NCCL at runtime using `dlopen`.

<a id="build-python"></a>

## Building Python Package from Source

The Python package is located at `python-package/`. There are several ways to build and
install the package from source:

1. Build C++ core with CMake first

> You can first build C++ library using CMake as described in [Building the Shared Library](#build-shared-lib).
> After compilation, a shared library will appear in `lib/` directory.
> On Linux distributions, the shared library is `lib/libxgboost.so`.
> The install script `pip install .` will reuse the shared library instead of compiling
> it from scratch, making it quite fast to run.

> ```console
> $ cd python-package/
> $ pip install .  # Will re-use lib/libxgboost.so
> ```
1. Install the Python package directly

> If the shared object is not present, the Python project setup script will try to run the
> CMake build command automatically. Navigate to the `python-package/` directory and
> install the Python package by running:

> ```console
> $ cd python-package/
> $ pip install -v .
> ```

> which will invoke CMake underneath to build the shared library
> (`libxgboost.so` on Linux). To customize the CMake options,
> add the command-line argument
> `--config-settings cmake.define.[CMAKE_OPTION]=[OPTION_VALUE]`.
> (Pip 22.1+ is required.)

> For example:

> ```console
> $ pip install -v . \
>     --config-settings cmake.define.USE_CUDA=ON \
>     --config-settings cmake.define.USE_NCCL=ON
> ```

> Common CMake options (see [Building the Shared Library](#build-shared-lib) for the full list):

> - `USE_CUDA` — build with CUDA / GPU acceleration
> - `USE_NCCL` — build with NCCL for distributed GPU training
> - `USE_DLOPEN_NCCL` — load NCCL dynamically at runtime
> - `HIDE_CXX_SYMBOLS` — hide all C++ symbols in the shared library
> - `USE_OPENMP` — build with OpenMP (enabled by default on other platforms and unsupported on macOS)
> - `USE_THREADPOOL` — use the built-in thread pool for parallel execution (defaults to ON on macOS and OFF elsewhere). The two options are mutually exclusive.

> #### NOTE
> Verbose flag recommended

> As `pip install .` will build C++ code, it will take a while to complete.
> To ensure that the build is progressing successfully, we suggest that
> you add the verbose flag (`-v`) when invoking `pip install`.
1. Editable installation

> To further enable rapid development and iteration, we provide an **editable
> installation**.  In an editable installation, the installed package is simply a symbolic
> link to your working copy of the XGBoost source code. So every changes you make to your
> source directory will be immediately visible to the Python interpreter. To install
> XGBoost as editable installation, first build the shared library as previously described
> in [Running CMake and build](#running-cmake-and-build), then install the Python package with the `-e` flag:

> ```bash
> # Build shared library libxgboost.so
> cmake -B build -S . -GNinja
> cd build && ninja
> # Install as editable installation
> cd ../python-package
> pip install -e .
> ```
1. Reuse `libxgboost.so` from the system prefix.

> This option is useful for package managers that wish to separately package
> `libxgboost.so` and the XGBoost Python package. For example, Conda
> publishes `libxgboost` (for the shared library) and `py-xgboost`
> (for the Python package).

> To use this option, first make sure that `libxgboost.so` exists in the system library path:

> ```python
> import sys
> import pathlib
> libpath = pathlib.Path(sys.base_prefix).joinpath("lib", "libxgboost.so")
> assert libpath.exists()
> ```

> Then disable CMake with scikit-build-core’s `wheel.cmake` setting. This packages the
> Python sources without building or bundling a shared library; scikit-build-core targets
> `purelib` by default in this mode.

> ```bash
> cd python-package
> pip install . --config-settings wheel.cmake=false
> ```

#### NOTE
See [Notes on packaging XGBoost’s Python package](contrib/python_packaging.html.md) for instructions on packaging and distributing
XGBoost as Python distributions.

## Building R Package From Source

By default, the package installed by running `install.packages` is built from source
using the package from the [R-universe](https://dmlc.r-universe.dev/xgboost) or [CRAN](https://cran.r-project.org/).  Here we list some other options for installing the
development version.

### Installing the development version

Make sure you have installed git, CMake, and a recent C++ compiler supporting C++17 (see
the earlier sections for requirements of building the C++ core).

Due to the use of git-submodules, `remotes::install_github()` cannot be used to
install the latest version of R package. Thus, one has to run git to check out the code
first, see [Obtaining the Source Code](#get-source) on how to initialize the git repository for XGBoost. The
simplest way to install the R package after obtaining the source code is:

```bash
cd R-package
R CMD INSTALL .
```

The R package uses the built-in thread pool whenever OpenMP is disabled.

Use the environment variable `CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)` if you want to speed
up the build. As an alternative, the package can also be loaded through
`devtools::load_all()` from the same subfolder `R-package` in the repository’s root,
and by extension, can be installed through RStudio’s build panel if one adds that folder
`R-package` as an R package project in the RStudio IDE.

```R
library(devtools)
devtools::load_all(path = "/path/to/xgboost/R-package")
```

### Building R package with GPU support (Linux)

The requirements are similar as in [Building with GPU support](#build-gpu-support), so make sure to read it
first. On Linux, starting from the XGBoost directory, enable CUDA for the package build
and let `R CMD INSTALL` drive the complete installation:

```bash
XGBOOST_USE_CUDA=ON CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) R CMD INSTALL R-package
```

This source build requires the CUDA toolkit. Release binaries are built from the assembled
source package with `R CMD INSTALL --build` so that installing the resulting package
does not require the toolkit. Windows is not supported.

## Building JVM Packages

Building XGBoost4J using Maven requires Maven 3 or newer, Java 7+ and CMake 3.18+ for
compiling Java code as well as the Java Native Interface (JNI) bindings. In addition, a
Python script is used during configuration, make sure the command `python` is available
on your system path (some distros use the name `python3` instead of `python`).

Before you install XGBoost4J, you need to define environment variable `JAVA_HOME` as your JDK directory to ensure that your compiler can find `jni.h` correctly, since XGBoost4J relies on JNI to implement the interaction between the JVM and native libraries.

After your `JAVA_HOME` is defined correctly, it is as simple as run `mvn package` under jvm-packages directory to install XGBoost4J. You can also skip the tests by running `mvn -DskipTests=true package`, if you are sure about the correctness of your local setup.

To publish the artifacts to your local maven repository, run

```bash
mvn install
```

Or, if you would like to skip tests, run

```bash
mvn -DskipTests install
```

This command will publish the xgboost binaries, the compiled java classes as well as the java sources to your local repository. Then you can use XGBoost4J in your Java projects by including the following dependency in `pom.xml`:

```xml
<dependency>
  <groupId>ml.dmlc</groupId>
  <artifactId>xgboost4j</artifactId>
  <version>latest_source_version_num</version>
</dependency>
```

For sbt, please add the repository and dependency in build.sbt as following:

```scala
resolvers += "Local Maven Repository" at "file://"+Path.userHome.absolutePath+"/.m2/repository"

"ml.dmlc" % "xgboost4j" % "latest_source_version_num"
```

If you want to use XGBoost4J-Spark, replace `xgboost4j` with `xgboost4j-spark`.

#### NOTE
XGBoost4J-Spark requires Apache Spark 2.3+

XGBoost4J-Spark now requires **Apache Spark 3.4+**. Latest versions of XGBoost4J-Spark uses facilities of org.apache.spark.ml.param.shared extensively to provide for a tight integration with Spark MLLIB framework, and these facilities are not fully available on earlier versions of Spark.

Also, make sure to install Spark directly from [Apache website](https://spark.apache.org/). **Upstream XGBoost is not guaranteed to work with third-party distributions of Spark, such as Cloudera Spark.** Consult appropriate third parties to obtain their distribution of XGBoost.

### Additional System-dependent Features

- macOS builds use the built-in thread pool. On other platforms, pass `-Duse.openmp=OFF` to Maven to disable OpenMP.
- GPU support can be enabled by passing an additional flag to maven `mvn -Duse.cuda=ON install`. See [Building with GPU support](#build-gpu-support) for more info.

## Building the Documentation

See [Documentation and Examples](contrib/docs.html.md).
