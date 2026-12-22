# C API Tutorial

In this tutorial, we are going to install XGBoost library & configure the CMakeLists.txt file of our C/C++ application to link XGBoost library with our application. Later on, we will see some useful tips for using C API and code snippets as examples to use various functions available in C API to perform basic task like loading, training model & predicting on test dataset. For API reference, please visit [XGBoost C Package](../c.html.md)

> * [Requirements](#requirements)
> * [Install XGBoost on conda environment](#install-xgboost-on-conda-environment)
> * [Configure CMakeList.txt file of your application to link with XGBoost](#configure-cmakelist-txt-file-of-your-application-to-link-with-xgboost)
> * [Useful Tips To Remember](#useful-tips-to-remember)
> * [Sample examples along with Code snippet to use C API functions](#sample-examples-along-with-code-snippet-to-use-c-api-functions)

## Requirements

Install CMake - Follow the [cmake installation documentation](https://cmake.org/install/) for instructions.
Install Conda - Follow the [conda installation  documentation](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) for instructions

## Install XGBoost on conda environment

Run the following commands on your terminal. The below commands will install the XGBoost in your XGBoost folder of the repository cloned

```bash
# clone the XGBoost repository & its submodules
git clone --recursive https://github.com/dmlc/xgboost
cd xgboost
# Activate the Conda environment, into which we'll install XGBoost
conda activate [env_name]
# Build the compiled version of XGBoost inside the build folder
cmake -B build -S . -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
# install XGBoost in your conda environment (usually under [your home directory]/miniconda3)
cmake --build build --target install
```

## Configure CMakeList.txt file of your application to link with XGBoost

Here, we assume that your C++ application is using CMake for builds.

Use `find_package()` and `target_link_libraries()` in your application’s CMakeList.txt to link with the XGBoost library:

```cmake
cmake_minimum_required(VERSION 3.18)
project(your_project_name LANGUAGES C CXX VERSION your_project_version)
find_package(xgboost REQUIRED)
add_executable(your_project_name /path/to/project_file.c)
target_link_libraries(your_project_name xgboost::xgboost)
```

To ensure that CMake can locate the XGBoost library, supply `-DCMAKE_PREFIX_PATH=$CONDA_PREFIX` argument when invoking CMake. This option instructs CMake to locate the XGBoost library in `$CONDA_PREFIX`, which is where your Conda environment is located.

```bash
# Activate the Conda environment where we previously installed XGBoost
conda activate [env_name]
# Invoke CMake with CMAKE_PREFIX_PATH
cmake -B build -S . -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
# Build your application
cmake --build build
```

## Useful Tips To Remember

Below are some useful tips while using C API:

1. Error handling: Always check the return value of the C API functions.

1. In a C application: Use the following macro to guard all calls to XGBoost’s C API functions. The macro prints all the error/ exception occurred:

```c
#define safe_xgboost(call) {  \
  int err = (call); \
  if (err != 0) { \
    fprintf(stderr, "%s:%d: error in %s: %s\n", __FILE__, __LINE__, #call, XGBGetLastError());  \
    exit(1); \
  } \
}
```

In your application, wrap all C API function calls with the macro as follows:

```c
DMatrixHandle train;
char const *config =
    "{\"uri\": \"/path/to/training/dataset?format=libsvm\", \"silent\": 0}";
safe_xgboost(XGDMatrixCreateFromURI(config, &train));
```

1. In a C++ application: modify the macro `safe_xgboost` to throw an exception upon an error.

```cpp
#define safe_xgboost(call) {  \
  int err = (call); \
  if (err != 0) { \
    throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                        ": error in " + #call + ":" + XGBGetLastError());  \
  } \
}
```

1. Assertion technique: It works both in C/ C++. If expression evaluates to 0 (false), then the expression, source code filename, and line number are sent to the standard error, and then abort() function is called. It can be used to test assumptions made by you in the code.

```c
DMatrixHandle dmat;
char const *config =
    "{\"uri\": \"training_data.libsvm?format=libsvm\", \"silent\": 0}";
assert(XGDMatrixCreateFromURI(config, &dmat) == 0);
```

1. Always remember to free the allocated space by BoosterHandle & DMatrixHandle appropriately:

```c
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <xgboost/c_api.h>

int main(int argc, char** argv) {
  int silent = 0;

  BoosterHandle booster;

  // do something with booster

  //free the memory
  XGBoosterFree(booster);

  DMatrixHandle DMatrixHandle_param;

  // do something with DMatrixHandle_param

  // free the memory
  XGDMatrixFree(DMatrixHandle_param);

  return 0;
}
```

1. For tree models, it is important to use consistent data formats during training and scoring/ predicting otherwise it will result in wrong outputs.
   Example if we our training data is in `dense matrix` format then your prediction dataset should also be a `dense matrix` or if training in `libsvm` format then dataset for prediction should also be in `libsvm` format.
2. Always use strings for setting values to the parameters in booster handle object. The parameter value can be of any data type (e.g. int, char, float, double, etc), but they should always be encoded as strings.

```c
BoosterHandle booster;
XGBoosterSetParam(booster, "parameter_name", "0.1");
```

## Sample examples along with Code snippet to use C API functions

1. If the dataset is available in a file, it can be loaded into a `DMatrix` object using
   [`XGDMatrixCreateFromURI()`](../c.html.md#_CPPv422XGDMatrixCreateFromURIPKcP13DMatrixHandle).

```c
DMatrixHandle data; // handle to DMatrix
// Load the data from file & store it in data variable of DMatrixHandle datatype
char const *config =
    "{\"uri\": \"/path/to/file/filename?format=libsvm\", \"silent\": 0}";
safe_xgboost(XGDMatrixCreateFromURI(config, &data));
```

1. You can also create a `DMatrix` object from a 2D Matrix using the [`XGDMatrixCreateFromMat()`](../c.html.md#_CPPv422XGDMatrixCreateFromMatPKf9bst_ulong9bst_ulongfP13DMatrixHandle)

```c
// 1D matrix
const int data1[] = { 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0 };

// 2D matrix
const int ROWS = 6, COLS = 3;
const int data2[ROWS][COLS] = { {1, 2, 3}, {2, 4, 6}, {3, -1, 9}, {4, 8, -1}, {2, 5, 1}, {0, 1, 5} };
DMatrixHandle dmatrix1, dmatrix2;
// Pass the matrix, no of rows & columns contained in the matrix variable
// here '0' represents the missing value in the matrix dataset
// dmatrix variable will contain the created DMatrix using it
safe_xgboost(XGDMatrixCreateFromMat(data1, 1, 50, 0, &dmatrix));
// here -1 represents the missing value in the matrix dataset
safe_xgboost(XGDMatrixCreateFromMat(data2, ROWS, COLS, -1, &dmatrix2));
```

1. Create a Booster object for training & testing on dataset using [`XGBoosterCreate()`](../c.html.md#_CPPv415XGBoosterCreateA_K13DMatrixHandle9bst_ulongP13BoosterHandle)

```c
BoosterHandle booster;
const int eval_dmats_size;
// We assume that training and test data have been loaded into 'train' and 'test'
DMatrixHandle eval_dmats[eval_dmats_size] = {train, test};
safe_xgboost(XGBoosterCreate(eval_dmats, eval_dmats_size, &booster));
```

1. For each `DMatrix` object, set the labels using [`XGDMatrixSetFloatInfo()`](../c.html.md#_CPPv421XGDMatrixSetFloatInfo13DMatrixHandlePKcPKf9bst_ulong). Later you can access the label using [`XGDMatrixGetFloatInfo()`](../c.html.md#_CPPv421XGDMatrixGetFloatInfoK13DMatrixHandlePKcP9bst_ulongPPKf).

```c
const int ROWS=5, COLS=3;
const int data[ROWS][COLS] = { {1, 2, 3}, {2, 4, 6}, {3, -1, 9}, {4, 8, -1}, {2, 5, 1}, {0, 1, 5} };
DMatrixHandle dmatrix;

safe_xgboost(XGDMatrixCreateFromMat(data, ROWS, COLS, -1, &dmatrix));

// variable to store labels for the dataset created from above matrix
float labels[ROWS];

for (int i = 0; i < ROWS; i++) {
  labels[i] = i;
}

// Loading the labels
safe_xgboost(XGDMatrixSetFloatInfo(dmatrix, "label", labels, ROWS));

// reading the labels and store the length of the result
bst_ulong result_len;

// labels result
const float *result;

safe_xgboost(XGDMatrixGetFloatInfo(dmatrix, "label", &result_len, &result));

for(unsigned int i = 0; i < result_len; i++) {
  printf("label[%i] = %f\n", i, result[i]);
}
```

1. Set the parameters for the `Booster` object according to the requirement using [`XGBoosterSetParam()`](../c.html.md#_CPPv417XGBoosterSetParam13BoosterHandlePKcPKc) . Check out the full list of parameters available [here](../parameter.html.md) .

```c
BoosterHandle booster;
safe_xgboost(XGBoosterSetParam(booster, "booster", "gblinear"));
// default max_depth =6
safe_xgboost(XGBoosterSetParam(booster, "max_depth", "3"));
// default eta  = 0.3
safe_xgboost(XGBoosterSetParam(booster, "eta", "0.1"));
```

1. Train & evaluate the model using [`XGBoosterUpdateOneIter()`](../c.html.md#_CPPv422XGBoosterUpdateOneIter13BoosterHandlei13DMatrixHandle) and [`XGBoosterEvalOneIter()`](../c.html.md#_CPPv420XGBoosterEvalOneIter13BoosterHandleiA_13DMatrixHandleA_PKc9bst_ulongPPKc) respectively.

```c
int num_of_iterations = 20;
const char* eval_names[eval_dmats_size] = {"train", "test"};
const char* eval_result = NULL;

for (int i = 0; i < num_of_iterations; ++i) {
  // Update the model performance for each iteration
  safe_xgboost(XGBoosterUpdateOneIter(booster, i, train));

  // Give the statistics for the learner for training & testing dataset in terms of error after each iteration
  safe_xgboost(XGBoosterEvalOneIter(booster, i, eval_dmats, eval_names, eval_dmats_size, &eval_result));
  printf("%s\n", eval_result);
}
```

#### NOTE
For customized loss function, use [`XGBoosterBoostOneIter()`](../c.html.md#_CPPv421XGBoosterBoostOneIter13BoosterHandle13DMatrixHandlePfPf9bst_ulong) instead and manually specify the gradient and 2nd order gradient.

1. Predict the result on a test set using [`XGBoosterPredictFromDMatrix()`](../c.html.md#_CPPv427XGBoosterPredictFromDMatrix13BoosterHandle13DMatrixHandlePKcPPK9bst_ulongP9bst_ulongPPKf)

```c
char const config[] =
    "{\"training\": false, \"type\": 0, "
    "\"iteration_begin\": 0, \"iteration_end\": 0, \"strict_shape\": false}";
/* Shape of output prediction */
uint64_t const* out_shape;
/* Dimension of output prediction */
uint64_t out_dim;
/* Pointer to a thread local contiguous array, assigned in prediction function. */
float const* out_result = NULL;
safe_xgboost(
    XGBoosterPredictFromDMatrix(booster, dmatrix, config, &out_shape, &out_dim, &out_result));

for (unsigned int i = 0; i < output_length; i++){
  printf("prediction[%i] = %f \n", i, output_result[i]);
}
```

1. Get the number of features in your dataset using [`XGBoosterGetNumFeature()`](../c.html.md#_CPPv422XGBoosterGetNumFeature13BoosterHandleP9bst_ulong).

```c
bst_ulong num_of_features = 0;

// Assuming booster variable of type BoosterHandle is already declared
// and dataset is loaded and trained on booster
// storing the results in num_of_features variable
safe_xgboost(XGBoosterGetNumFeature(booster, &num_of_features));

// Printing number of features by type conversion of num_of_features variable from bst_ulong to unsigned long
printf("num_feature: %lu\n", (unsigned long)(num_of_features));
```

1. Save the model using [`XGBoosterSaveModel()`](../c.html.md#_CPPv418XGBoosterSaveModel13BoosterHandlePKc)

```c
BoosterHandle booster;
const char *model_path = "/path/of/model.json";
safe_xgboost(XGBoosterSaveModel(booster, model_path));
```

1. Load the model using [`XGBoosterLoadModel()`](../c.html.md#_CPPv418XGBoosterLoadModel13BoosterHandlePKc)

```c
BoosterHandle booster;
const char *model_path = "/path/of/model.json";

// create booster handle first
safe_xgboost(XGBoosterCreate(NULL, 0, &booster));

// set the model parameters here

// load model
safe_xgboost(XGBoosterLoadModel(booster, model_path));

// predict the model here
```

1. Free all the internal structure used in your code using [`XGDMatrixFree()`](../c.html.md#_CPPv413XGDMatrixFree13DMatrixHandle) and [`XGBoosterFree()`](../c.html.md#_CPPv413XGBoosterFree13BoosterHandle). This step is important to prevent memory leak.

```c
safe_xgboost(XGDMatrixFree(dmatrix));
safe_xgboost(XGBoosterFree(booster));
```
