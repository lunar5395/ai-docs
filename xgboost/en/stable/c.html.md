# XGBoost C Package

XGBoost implements a set of C API designed for various bindings, we maintain its stability
and the CMake/make build interface.  See [C API Tutorial](tutorials/c_api_tutorial.html.md) for an
introduction and `demo/c-api/` for related examples.  Also one can generate doxygen
document by providing `-DBUILD_C_DOC=ON` as parameter to `CMake` during build, or
simply look at function comments in `include/xgboost/c_api.h`. The reference is exported
to sphinx with the help of breathe, which doesn’t contain links to examples but might be
easier to read. For the original doxygen pages please visit:

* [C API documentation (latest master branch)](./dev/c__api_8h.html)
* [C API documentation (last stable release)](https://xgboost.readthedocs.io/en/stable/dev/c__api_8h.html)

## C API Reference

> * [Library](#library)
> * [DMatrix](#dmatrix)
>   * [Streaming](#streaming)
> * [Booster](#booster)
>   * [Prediction](#prediction)
>   * [Serialization](#serialization)
> * [Collective](#collective)

### Library

### *group* Library

These functions are used to obtain general information about XGBoost including version, build info and current global configuration. 

### Typedefs

### typedef void \*DMatrixHandle

Handle to the DMatrix. 

### typedef void \*BoosterHandle

Handle to the Booster. 

### typedef void \*CategoriesHandle

Handle to the categories container. 

**Since**
: 3.2.0 

### Functions

### void XGBoostVersion(int \*major, int \*minor, int \*patch)

Return the version of the XGBoost library. 

The output variable is only written if it’s not NULL.

* **Parameters:**
  * **major** – Store the major version number. 
  * **minor** – Store the minor version number. 
  * **patch** – Store the patch (revision) number. 

### int XGBuildInfo(char const \*\*out)

Get compile information of the shared XGBoost library. 

* **Parameters:**
  **out** – string encoded JSON object containing build flags and dependency versions.
* **Returns:**
  0 when success, -1 when failure happens 

### const char \*XGBGetLastError()

Get the string message of the last error. 

Most functions in XGBoost returns 0 when success and non-zero when an error occurred. In the case of error, [XGBGetLastError](#group__Library_1ga28f4dca0483368bfbc7ee8160310ab63) can be used to retrieve the error message

This function is thread safe.

* **Returns:**
  The error message from the last error. 

### int XGBRegisterLogCallback(void (\*callback)(const char\*))

register callback function for LOG(INFO) messages – helpful messages that are not errors. 

#### NOTE
This function can be called by multiple threads. The callback function will run on the thread that registered it.

* **Returns:**
  0 when success, -1 when failure happens 

### int XGBSetGlobalConfig(char const \*config)

Set global configuration (collection of parameters that apply globally). This function accepts the list of key-value pairs representing the global-scope parameters to be configured. The list of key-value pairs are passed in as a JSON string. 

* **Parameters:**
  **config** – a JSON string representing the list of key-value pairs. The JSON object shall be flat: no value can be a JSON object or an array. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBGetGlobalConfig(char const \*\*out_config)

Get current global configuration (collection of parameters that apply globally). 

* **Parameters:**
  **out_config** – pointer to received returned global configuration, represented as a JSON string. 
* **Returns:**
  0 when success, -1 when failure happens 

### DMatrix

### *group* DMatrix

DMatrix is the basic data storage for XGBoost used by all XGBoost algorithms including both training, prediction and explanation. There are a few variants of `DMatrix` including normal `DMatrix`, which is a CSR matrix, `QuantileDMatrix`, which is used by histogram-based tree methods for saving memory, and lastly the experimental external-memory-based DMatrix, which reads data in batches during training. For the last two variants, see the [Streaming](#group__Streaming) group. 

### Functions

### int XGDMatrixCreateFromURI(char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

load a data matrix 

* **Parameters:**
  * **config** – JSON encoded parameters for DMatrix construction. Accepted fields are:
    * uri: The URI of the input file. The URI parameter `format` is required when loading text data. 

      See [Text Input Format of DMatrix](tutorials/input_format.html.md) for more info.
    * silent (optional): Whether to print message during loading. Default to true.
    * data_split_mode (optional, deprecated): Data split mode. Only row-wise split is supported; column-wise split has been removed and is rejected. Default to row. 
  * **out** – a loaded data matrix 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromColumnar(char const \*data, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix from columnar data. (table) 

A special type of input to the `DMatrix` is the columnar format, which refers to column-based dataframes. XGBoost can accept both numeric data types like integers and floats, along with the categorical type, called dictionary in arrow’s term. The addition of categorical type is introduced in 3.1.0. The dataframe is represented by a list array interfaces with one object for each column.

A categorical type is represented by 3 buffers, the validity mask, the names of the categories (called index for most of the dataframe implementation), and the codes used to represent the categories in the rows. XGBoost consumes a categorical column by accepting two JSON-encoded arrow arrays in a list. The first item in the list is a JSON object with `{"offsets": IntegerArray, "values": StringArray }` representing the string names defined by the arrow columnar format. The second buffer is an masked integer array that stores the categorical codes along with the validity mask:

```javascript
[
  // categorical column, represented as an array (list)
  [
    {
      'offsets':
      {
        'data': (129412626415808, True),
        'typestr': '<i4', 'version': 3, 'strides': None, 'shape': (3,), 'mask': None
      },
      'values':
      {
        'data': (129412626416000, True),
        'typestr': '|u1', 'version': 3, 'strides': None, 'shape': (7,), 'mask': None
      }
    },
    {
      'data': (106200854378448, True),
      'typestr': '<i1', 'version': 3, 'strides': None, 'shape': (2,), 'mask': None
    }
  ],
  // numeric column, represented as an object, same number of rows as the previous column (2)
  {
    'data': (106200854378448, True),
    'typestr': '<f4', 'version': 3, 'strides': None, 'shape': (2,), 'mask': None
  }
]
```

As for numeric inputs, it’s the same as dense array.

* **Parameters:**
  * **data** – A list of JSON-encoded array interfaces. 
  * **config** – See [XGDMatrixCreateFromDense](#group__DMatrix_1ga3e836a891df997bee524a18e16b8e540) for details. 
  * **out** – The created DMatrix.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromCSR(char const \*indptr, char const \*indices, char const \*data, bst_ulong ncol, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix from CSR matrix. 

* **Parameters:**
  * **indptr** – JSON encoded **array_interface** to row pointers in CSR. 
  * **indices** – JSON encoded **array_interface** to column indices in CSR. 
  * **data** – JSON encoded **array_interface** to values in CSR. 
  * **ncol** – The number of columns. 
  * **config** – See [XGDMatrixCreateFromDense](#group__DMatrix_1ga3e836a891df997bee524a18e16b8e540) for details. 
  * **out** – The created dmatrix
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromDense(char const \*data, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix from dense array. 

The array interface is defined in [https://numpy.org/doc/2.1/reference/arrays.interface.html](https://numpy.org/doc/2.1/reference/arrays.interface.html) We encode the interface as a JSON object.

* **Parameters:**
  * **data** – JSON encoded **array_interface** to array values. 
  * **config** – JSON encoded configuration. Required values are:
    * missing: Which value to represent missing value.
    * nthread (optional): Number of threads used for initializing DMatrix.
    * data_split_mode (optional, deprecated): Data split mode. Only row-wise split is supported; column-wise split has been removed and is rejected. Default to row. 
  * **out** – The created DMatrix
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromCSC(char const \*indptr, char const \*indices, char const \*data, bst_ulong nrow, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix from a CSC matrix. 

* **Parameters:**
  * **indptr** – JSON encoded **array_interface** to column pointers in CSC. 
  * **indices** – JSON encoded **array_interface** to row indices in CSC. 
  * **data** – JSON encoded **array_interface** to values in CSC. 
  * **nrow** – The number of rows in the matrix. 
  * **config** – See [XGDMatrixCreateFromDense](#group__DMatrix_1ga3e836a891df997bee524a18e16b8e540) for details. 
  * **out** – The created dmatrix.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromMat(const float \*data, bst_ulong nrow, bst_ulong ncol, float missing, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

create matrix content from dense matrix 

* **Parameters:**
  * **data** – pointer to the data space 
  * **nrow** – number of rows 
  * **ncol** – number columns 
  * **missing** – which value to represent missing value 
  * **out** – created dmatrix 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromMat_omp(const float \*data, bst_ulong nrow, bst_ulong ncol, float missing, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out, int nthread)

create matrix content from dense matrix 

* **Parameters:**
  * **data** – pointer to the data space 
  * **nrow** – number of rows 
  * **ncol** – number columns 
  * **missing** – which value to represent missing value 
  * **out** – created dmatrix 
  * **nthread** – number of threads (up to maximum cores available, if <=0 use all cores) 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromCudaColumnar(char const \*data, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create DMatrix from CUDA columnar format. (cuDF) 

See [XGDMatrixCreateFromColumnar](#group__DMatrix_1gad821e2318362d3ca45c5a396bea846c7) for a brief description of the columnar format.

* **Parameters:**
  * **data** – A list of JSON-encoded array interfaces. 
  * **config** – See [XGDMatrixCreateFromDense](#group__DMatrix_1ga3e836a891df997bee524a18e16b8e540) for details. 
  * **out** – Created dmatrix
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixCreateFromCudaArrayInterface(char const \*data, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create DMatrix from CUDA array. 

* **Parameters:**
  * **data** – JSON encoded **cuda_array_interface** for array data. 
  * **config** – JSON encoded configuration. Required values are:
    * missing: Which value to represent missing value.
    * nthread (optional): Number of threads used for initializing DMatrix.
    * data_split_mode (optional, deprecated): Data split mode. Only row-wise split is supported; column-wise split has been removed and is rejected. Default to row. 
  * **out** – created dmatrix 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSliceDMatrix([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const int \*idxset, bst_ulong len, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

create a new dmatrix from sliced content of existing matrix 

* **Parameters:**
  * **handle** – instance of data matrix to be sliced 
  * **idxset** – index set 
  * **len** – length of index set 
  * **out** – a sliced new matrix 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSliceDMatrixEx([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const int \*idxset, bst_ulong len, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out, int allow_groups)

create a new dmatrix from sliced content of existing matrix 

* **Parameters:**
  * **handle** – instance of data matrix to be sliced 
  * **idxset** – index set 
  * **len** – length of index set 
  * **out** – a sliced new matrix 
  * **allow_groups** – allow slicing of an array with groups 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixFree([DMatrixHandle](#_CPPv413DMatrixHandle) handle)

Free a DMatrix object. 

* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSaveBinary([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*fname, int silent)

Save the DMatrix object into a file. `QuantileDMatrix` and external memory DMatrix are not supported. 

* **Parameters:**
  * **handle** – a instance of data matrix 
  * **fname** – File name 
  * **silent** – print statistics when saving
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSetInfoFromInterface([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*field, char const \*data)

Set content in array interface to a content in info. 

* **Parameters:**
  * **handle** – An instance of data matrix 
  * **field** – Field name. 
  * **data** – JSON encoded **array_interface** to values in the dense matrix/vector.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSetFloatInfo([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, const float \*array, bst_ulong len)

set float vector to a content in info 

* **Parameters:**
  * **handle** – a instance of data matrix 
  * **field** – field name, can be label, weight 
  * **array** – pointer to float vector 
  * **len** – length of array 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixSetUIntInfo([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, const unsigned \*array, bst_ulong len)

### *Deprecated:*

since 2.1.0

Use [XGDMatrixSetInfoFromInterface](#group__DMatrix_1gad3177f4c5d12a5e56e818e66514b41e7) instead. 

### int XGDMatrixSetStrFeatureInfo([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, const char \*\*features, const bst_ulong size)

Set string encoded information of all features. 

Accepted fields are:
* feature_name
* feature_type

```c
char const* feat_names [] {"feat_0", "feat_1"};
[XGDMatrixSetStrFeatureInfo](#group__DMatrix_1ga158162232a7c2b3380942bbe1071bc74)(handle, "feature_name", feat_names, 2);

// i for integer, q for quantitive, c for categorical.  Similarly "int" and "float"
// are also recognized.
char const* feat_types [] {"i", "q"};
[XGDMatrixSetStrFeatureInfo](#group__DMatrix_1ga158162232a7c2b3380942bbe1071bc74)(handle, "feature_type", feat_types, 2);
```

 * **Parameters:**
  * **handle** – An instance of data matrix 
  * **field** – Field name 
  * **features** – Pointer to array of strings. 
  * **size** – Size of `features` pointer (number of strings passed in).
* **Returns:**
  0 when success, -1 when failure happens

### int XGDMatrixGetStrFeatureInfo([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, bst_ulong \*size, const char \*\*\*out_features)

Get string encoded information of all features. 

Accepted fields are:
* feature_name
* feature_type

Caller is responsible for copying out the data, before next call to any API function of XGBoost.

```c
char const **c_out_features = NULL;
bst_ulong out_size = 0;

// Asumming the feature names are already set by `XGDMatrixSetStrFeatureInfo`.
[XGDMatrixGetStrFeatureInfo](#group__DMatrix_1ga90cb0e25321e1977fc3986be829575d7)(handle, "feature_name", &out_size,
                           &c_out_features)

for (bst_ulong i = 0; i < out_size; ++i) {
// Here we are simply printing the string.  Copy it out if the feature name is
// useful after printing.
  printf("feature %lu: %s\n", i, c_out_features[i]);
}
```

 * **Parameters:**
  * **handle** – An instance of data matrix 
  * **field** – Field name 
  * **size** – Size of output pointer `features` (number of strings returned). 
  * **out_features** – Address of a pointer to array of strings. Result is stored in thread local memory.
* **Returns:**
  0 when success, -1 when failure happens

### int XGDMatrixGetCategories([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*config, [CategoriesHandle](#_CPPv416CategoriesHandle) \*out)

Create an opaque handle to the internal category container. 


The container should be freed by [XGBCategoriesFree](#group__DMatrix_1gaf532dbb8cc3ca83957d1f963f9d29166)

**Since**
: 3.2.0

```c
[DMatrixHandle](#group__Library_1ga79787d32dbf589626a850cd9cd34dbe6) fmat;
// Create a DMatrix from categorical data
// ...
[CategoriesHandle](#group__Library_1ga2d4a562d1031dcb70d74a35a882ad18b) cats;
int err = [XGBoosterGetCategories](#group__Booster_1ga5d803baa194b181ce19e4b39d331bdc4)(fmat, NULL, &cats)
if (err != 0) {
    exit(-1);
}
err = [XGBCategoriesFree](#group__DMatrix_1gaf532dbb8cc3ca83957d1f963f9d29166)(cats);
if (err != 0) {
    exit(-1);
}
```

 #### NOTE
Experimental API, subject to change in the future.

* **Parameters:**
  * **handle** – An instance of the data matrix. 
  * **config** – Unused, reserved for the future. 
  * **out** – Created handle to the category container. Set to NULL if there’s no category.
* **Returns:**
  0 when success, -1 when failure happens.

### int XGDMatrixGetCategoriesExportToArrow([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*config, [CategoriesHandle](#_CPPv416CategoriesHandle) \*out, char const \*\*export_out)

Create an opaque handle to the internal container and export it to arrow. 


The container should be freed by [XGBCategoriesFree](#group__DMatrix_1gaf532dbb8cc3ca83957d1f963f9d29166)

**Since**
: 3.2.0

#### NOTE
Experimental API, subject to change in the future.

* **Parameters:**
  * **handle** – An instance of the data matrix. 
  * **config** – Unused, reserved for the future. 
  * **out** – Created handle to the category container 
  * **export_out** – JSON encoded array of categories, with length equal to the number of features.
* **Returns:**
  0 when success, -1 when failure happens. 

### int XGBCategoriesFree([CategoriesHandle](#_CPPv416CategoriesHandle) handle)

Free the opaque handle. 

**Since**
: 3.2.0

#### NOTE
Experimental API, subject to change in the future.

* **Parameters:**
  **handle** – An instance of the category container.
* **Returns:**
  0 when success, -1 when failure happens. 

### int XGDMatrixSetDenseInfo([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, void const \*data, bst_ulong size, int type)

### *Deprecated:*

since 2.1.0

Use [XGDMatrixSetInfoFromInterface](#group__DMatrix_1gad3177f4c5d12a5e56e818e66514b41e7) instead. 

### int XGDMatrixGetInfoRef([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*field, char const \*\*out_array)

Get a reference to data like label or weight. 

This method replaces the existing [XGDMatrixGetFloatInfo](#group__DMatrix_1gaecc0dbd4127a8d82383f62148082541b) and [XGDMatrixGetUIntInfo](#group__DMatrix_1gaa0978ddfaf81b638f8fa2b474a11388d) to support non-vector (like a matrix) output. The output data directly references the internal storage, as a result, it’s read-only and user should copy data before the next XGBoost call.

**Since**
: 3.2.0

* **Parameters:**
  * **handle** – An instance of data matrix 
  * **field** – Field name 
  * **out_array** – JSON encoded \_\_(cuda)_array_interface_\_ to the output.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixGetFloatInfo(const [DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, bst_ulong \*out_len, const float \*\*out_dptr)

get float info vector from matrix. 

* **Parameters:**
  * **handle** – a instance of data matrix 
  * **field** – field name 
  * **out_len** – used to set result length 
  * **out_dptr** – pointer to the result 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixGetUIntInfo(const [DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*field, bst_ulong \*out_len, const unsigned \*\*out_dptr)

get uint32 info vector from matrix 

* **Parameters:**
  * **handle** – a instance of data matrix 
  * **field** – field name 
  * **out_len** – The length of the field. 
  * **out_dptr** – pointer to the result 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixNumRow([DMatrixHandle](#_CPPv413DMatrixHandle) handle, bst_ulong \*out)

Get the number of rows from a DMatrix. 

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **out** – The address to hold number of rows. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixNumCol([DMatrixHandle](#_CPPv413DMatrixHandle) handle, bst_ulong \*out)

Get the number of columns from a DMatrix. 

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **out** – The output of number of columns 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixNumNonMissing([DMatrixHandle](#_CPPv413DMatrixHandle) handle, bst_ulong \*out)

Get number of valid values from a DMatrix. 

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **out** – The output of number of non-missing values
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixDataSplitMode([DMatrixHandle](#_CPPv413DMatrixHandle) handle, bst_ulong \*out)

Get the data split mode from DMatrix. 

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **out** – The output of the data split mode
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixGetDataAsCSR([DMatrixHandle](#_CPPv413DMatrixHandle) const handle, char const \*config, bst_ulong \*out_indptr, unsigned \*out_indices, float \*out_data)

Get the predictors from DMatrix as CSR matrix for testing. If this is a quantized DMatrix, quantized values are returned instead. 

Unlike most of XGBoost C functions, caller of `XGDMatrixGetDataAsCSR` is required to allocate the memory for return buffer instead of using thread local memory from XGBoost. This is to avoid allocating a huge memory buffer that can not be freed until exiting the thread.

**Since**
: 1.7.0

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **config** – JSON configuration string. At the moment it should be an empty document, preserved for future use. 
  * **out_indptr** – indptr of output CSR matrix. 
  * **out_indices** – Column index of output CSR matrix. 
  * **out_data** – Data value of CSR matrix.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGDMatrixGetQuantileCut([DMatrixHandle](#_CPPv413DMatrixHandle) const handle, char const \*config, char const \*\*out_indptr, char const \*\*out_data)

Export the quantile cuts used for training histogram-based models like `hist` and `approx`. Useful for model compression. 

**Since**
: 2.0.0

* **Parameters:**
  * **handle** – the handle to the DMatrix 
  * **config** – JSON configuration string. At the moment it should be an empty document, preserved for future use.
  * **out_indptr** – indptr of output CSC matrix represented by a JSON encoded \_\_(cuda_)array_interface_\_. 
  * **out_data** – Data value of CSC matrix represented by a JSON encoded \_\_(cuda_)array_interface_\_. 

<a id="c-streaming"></a>

#### Streaming

### *group* Streaming

Quantile DMatrix and external memory DMatrix can be created from batches of data. 

There are 2 sets of data callbacks for DMatrix. The first one is currently exclusively used by JVM packages. It uses `[XGBoostBatchCSR](#structXGBoostBatchCSR)` to accept batches for CSR formated input, and concatenate them into 1 final big CSR. The related functions are:

* [XGBCallbackSetData](#group__Streaming_1ga347c31075452d3cb884abc0f719917ad)
* [XGBCallbackDataIterNext](#group__Streaming_1ga036440773a5795ec46404aa5c217f8fa)
* [XGDMatrixCreateFromDataIter](#group__Streaming_1ga693492bbdc155ec9f12042a37fb9052c)

Another set is used by external data iterator. It accepts foreign data iterators as callbacks. There are 2 different senarios where users might want to pass in callbacks instead of raw data. First it’s the Quantile DMatrix used by the hist and GPU-based hist tree method. For this case, the data is first compressed by quantile sketching then merged. This is particular useful for distributed setting as it eliminates 2 copies of data. First one by a `concat` from external library to make the data into a blob for normal DMatrix initialization, another one by the internal CSR copy of DMatrix.

The second use case is external memory support where users can pass a custom data iterator into XGBoost for loading data in batches. For both cases, the iterator is only used during the construction of the DMatrix and can be safely freed after construction finishes. There are short notes on each of the use cases in respected DMatrix factory function.

Related functions are:

##### Factory functions

<a id="group__Streaming_1autotoc_md0"></a>

* [XGDMatrixCreateFromCallback](#group__Streaming_1ga41fbed4c98bde6625c3a1b65fea3c6e9) for external memory
* [XGQuantileDMatrixCreateFromCallback](#group__Streaming_1gacda4c56a0906ec81f1d1328e768bf831) for quantile DMatrix
* [XGExtMemQuantileDMatrixCreateFromCallback](#group__Streaming_1gab3a9426c5b42c1f4ef53aa64f092f3b2) for External memory Quantile DMatrix

##### Proxy that callers can use to pass data to XGBoost

<a id="group__Streaming_1autotoc_md1"></a>

* [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
* [XGDMatrixCallbackNext](#group__Streaming_1gaaab0c0ce234827f980304d57d19da57d)
* [DataIterResetCallback](#group__Streaming_1gae44fbbf7add14c93caba0771e03faedd)
* [XGProxyDMatrixSetDataCudaArrayInterface](#group__Streaming_1gaecb0c1fef557ab9b818f7d14bc8bbd16)
* [XGProxyDMatrixSetDataColumnar](#group__Streaming_1ga7c68ce2b84f3e8608ba5bbebb1edd4c7)
* [XGProxyDMatrixSetDataCudaColumnar](#group__Streaming_1gadcc5916a26539460d2a61e06dd25bd9e)
* [XGProxyDMatrixSetDataDense](#group__Streaming_1gab31237395c8aaab6b0cd51ae87beaa51)
* [XGProxyDMatrixSetDataCSR](#group__Streaming_1ga175be53e1696b7b5e1b986cb8a6f5d6a)
* … (data setters) 

### Typedefs

### typedef void \*DataIterHandle

handle to a external data iterator 

### typedef void \*DataHolderHandle

handle to an internal data holder. 

### typedef int XGBCallbackSetData([DataHolderHandle](#_CPPv416DataHolderHandle) handle, [XGBoostBatchCSR](#_CPPv415XGBoostBatchCSR) batch)

Callback to set the data to handle,. 

* **Param handle:**
  The handle to the callback. 
* **Param batch:**
  The data content to be set. 

### typedef int XGBCallbackDataIterNext([DataIterHandle](#_CPPv414DataIterHandle) data_handle, [XGBCallbackSetData](#_CPPv418XGBCallbackSetData) \*set_function, [DataHolderHandle](#_CPPv416DataHolderHandle) set_function_handle)

The data reading callback function. The iterator will be able to give subset of batch in the data. 

If there is data, the function will call set_function to set the data.

* **Param data_handle:**
  The handle to the callback. 
* **Param set_function:**
  The batch returned by the iterator 
* **Param set_function_handle:**
  The handle to be passed to set function. 
* **Return:**
  0 if we are reaching the end and batch is not returned. 

### typedef int XGDMatrixCallbackNext([DataIterHandle](#_CPPv414DataIterHandle) iter)

Callback function prototype for getting next batch of data. 

* **Param iter:**
  A handler to the user defined iterator.
* **Return:**
  0 when success, -1 when failure happens. 

### typedef void DataIterResetCallback([DataIterHandle](#_CPPv414DataIterHandle) handle)

Callback function prototype for resetting the external iterator. 

### Functions

### int XGDMatrixCreateFromDataIter([DataIterHandle](#_CPPv414DataIterHandle) data_handle, [XGBCallbackDataIterNext](#_CPPv423XGBCallbackDataIterNext) \*callback, const char \*cache_info, float missing, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix from a data iterator. 

* **Parameters:**
  * **data_handle** – The handle to the data. 
  * **callback** – The callback to get the data. 
  * **cache_info** – Additional information about cache file, can be null. 
  * **missing** – Which value to represent missing value. 
  * **out** – The created DMatrix 
* **Returns:**
  0 when success, -1 when failure happens. 

### int XGProxyDMatrixCreate([DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a DMatrix proxy for setting data, can be freed by [XGDMatrixFree](#group__DMatrix_1ga2d148bb68942afe5a572c2b9a854de4a). 

Second set of callback functions, used by constructing Quantile DMatrix or external memory DMatrix using a custom iterator.

The DMatrix proxy is only a temporary reference (wrapper) to the actual user data. For instance, if a dense matrix (like a numpy array) is passed into the proxy DMatrix via the [XGProxyDMatrixSetDataDense](#group__Streaming_1gab31237395c8aaab6b0cd51ae87beaa51) method, then the proxy DMatrix holds only a reference and the input array cannot be freed until the next iteration starts, signaled by a call to the [XGDMatrixCallbackNext](#group__Streaming_1gaaab0c0ce234827f980304d57d19da57d) by XGBoost. It’s called `ProxyDMatrix` because it reuses the interface of the DMatrix class in XGBoost, but it’s just a mid interface for the [XGDMatrixCreateFromCallback](#group__Streaming_1ga41fbed4c98bde6625c3a1b65fea3c6e9) and related constructors to consume various user input types.

```text
User inputs -> Proxy DMatrix (wrapper) -> Actual DMatrix
```

* **Parameters:**
  **out** – The created Proxy DMatrix.
* **Returns:**
  0 when success, -1 when failure happens. 

### int XGDMatrixCreateFromCallback([DataIterHandle](#_CPPv414DataIterHandle) iter, [DMatrixHandle](#_CPPv413DMatrixHandle) proxy, [DataIterResetCallback](#_CPPv421DataIterResetCallback) \*reset, [XGDMatrixCallbackNext](#_CPPv421XGDMatrixCallbackNext) \*next, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create an external memory DMatrix with data iterator. 

Short note for how to use second set of callback for external memory data support:

* Step 0: Define a data iterator with 2 methods `reset`, and `next`.
* Step 1: Create a DMatrix proxy by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34) and hold the handle.
* Step 2: Pass the iterator handle, proxy handle and 2 methods into [XGDMatrixCreateFromCallback](#group__Streaming_1ga41fbed4c98bde6625c3a1b65fea3c6e9), along with other parameters encoded as a JSON object.
* Step 3: Call appropriate data setters in `next` functions.

* **Parameters:**
  * **iter** – A handle to external data iterator. 
  * **proxy** – A DMatrix proxy handle created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34). 
  * **reset** – Callback function resetting the iterator state. 
  * **next** – Callback function yielding the next batch of data. 
  * **config** – JSON encoded parameters for DMatrix construction. Accepted fields are:
    * missing: Which value to represent missing value
    * cache_prefix: The path of cache file, caller must initialize all the directories in this path.
    * nthread (optional): Number of threads used for initializing DMatrix. 
  * **out** – **[out]** The created external memory DMatrix
* **Returns:**
  0 when success, -1 when failure happens 

### int XGQuantileDMatrixCreateFromCallback([DataIterHandle](#_CPPv414DataIterHandle) iter, [DMatrixHandle](#_CPPv413DMatrixHandle) proxy, [DataIterHandle](#_CPPv414DataIterHandle) ref, [DataIterResetCallback](#_CPPv421DataIterResetCallback) \*reset, [XGDMatrixCallbackNext](#_CPPv421XGDMatrixCallbackNext) \*next, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a Quantile DMatrix with a data iterator. 

Short note for how to use the second set of callback for (GPU)Hist tree method:

* Step 0: Define a data iterator with 2 methods `reset`, and `next`.
* Step 1: Create a DMatrix proxy by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34) and hold the handle.
* Step 2: Pass the iterator handle, proxy handle and 2 methods into [XGQuantileDMatrixCreateFromCallback](#group__Streaming_1gacda4c56a0906ec81f1d1328e768bf831).
* Step 3: Call appropriate data setters in `next` functions.

See test_iterative_dmatrix.cu or Python interface for examples.

* **Parameters:**
  * **iter** – A handle to external data iterator. 
  * **proxy** – A DMatrix proxy handle created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34). 
  * **ref** – Reference DMatrix for providing quantile information. 
  * **reset** – Callback function resetting the iterator state. 
  * **next** – Callback function yielding the next batch of data. 
  * **config** – JSON encoded parameters for DMatrix construction. Accepted fields are:
    * missing: Which value to represent missing value
    * nthread (optional): Number of threads used for initializing DMatrix.
    * max_bin (optional): Maximum number of bins for building histogram. Must be consistent with the corresponding booster training parameter.
    * max_quantile_blocks (optional, deprecated): This parameter no longer has any effect and will be removed in a future release. 
  * **out** – The created Quantile DMatrix.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGExtMemQuantileDMatrixCreateFromCallback([DataIterHandle](#_CPPv414DataIterHandle) iter, [DMatrixHandle](#_CPPv413DMatrixHandle) proxy, [DataIterHandle](#_CPPv414DataIterHandle) ref, [DataIterResetCallback](#_CPPv421DataIterResetCallback) \*reset, [XGDMatrixCallbackNext](#_CPPv421XGDMatrixCallbackNext) \*next, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) \*out)

Create a Quantile DMatrix backed by external memory. 

See [Using XGBoost External Memory Version](tutorials/external_memory.html.md) for more info.

**Since**
: 3.0.0

* cache_host_ratio (optioinal): For GPU-based inputs, XGBoost can split the cache into host and device portitions to reduce the data transfer overhead. This parameter specifies the size of host cache compared to the size of the entire cache: `host / (host + device)`. 

#### NOTE
This is experimental and subject to change.

* **Parameters:**
  * **out** – The created Quantile DMatrix.
  * **iter** – A handle to external data iterator. 
  * **proxy** – A DMatrix proxy handle created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34). 
  * **ref** – Reference DMatrix for providing quantile information. 
  * **reset** – Callback function resetting the iterator state. 
  * **next** – Callback function yielding the next batch of data. 
  * **config** – JSON encoded parameters for DMatrix construction. Accepted fields are:
    * missing: Which value to represent missing value
    * cache_prefix: The path of cache file, caller must initialize all the directories in this path.
    * nthread (optional): Number of threads used for initializing DMatrix.
    * max_bin (optional): Maximum number of bins for building histogram. Must be consistent with the corresponding booster training parameter.
    * on_host (optional): Whether the data should be placed on host memory. Used by GPU inputs.
    * min_cache_page_bytes (optional): The minimum number of bytes for each internal GPU page. Set to 0 to disable page concatenation. Automatic configuration if the parameter is not provided or set to None.
    * max_quantile_blocks (optional, deprecated): This parameter no longer has any effect and will be removed in a future release.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGProxyDMatrixSetDataCudaArrayInterface([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*data)

Set data on a DMatrix proxy. 

* **Parameters:**
  * **handle** – A DMatrix proxy created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
  * **data** – Null terminated JSON document string representation of CUDA array interface.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGProxyDMatrixSetDataColumnar([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*data)

Set columnar (table) data on a DMatrix proxy. 

* **Parameters:**
  * **handle** – A DMatrix proxy created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
  * **data** – See [XGDMatrixCreateFromColumnar](#group__DMatrix_1gad821e2318362d3ca45c5a396bea846c7) for details.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGProxyDMatrixSetDataCudaColumnar([DMatrixHandle](#_CPPv413DMatrixHandle) handle, const char \*data)

Set CUDA-based columnar (table) data on a DMatrix proxy. 

* **Parameters:**
  * **handle** – A DMatrix proxy created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
  * **data** – See [XGDMatrixCreateFromColumnar](#group__DMatrix_1gad821e2318362d3ca45c5a396bea846c7) for details.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGProxyDMatrixSetDataDense([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*data)

Set data on a DMatrix proxy. 

* **Parameters:**
  * **handle** – A DMatrix proxy created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
  * **data** – Null terminated JSON document string representation of array interface.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGProxyDMatrixSetDataCSR([DMatrixHandle](#_CPPv413DMatrixHandle) handle, char const \*indptr, char const \*indices, char const \*data, bst_ulong ncol)

Set data on a DMatrix proxy. 

* **Parameters:**
  * **handle** – A DMatrix proxy created by [XGProxyDMatrixCreate](#group__Streaming_1ga8eb52e44ca26bf3742f97bb605c9fe34)
  * **indptr** – JSON encoded **array_interface** to row pointer in CSR. 
  * **indices** – JSON encoded **array_interface** to column indices in CSR. 
  * **data** – JSON encoded **array_interface** to values in CSR.. 
  * **ncol** – The number of columns of input CSR matrix.
* **Returns:**
  0 when success, -1 when failure happens 

### struct XGBoostBatchCSR

 *#include <c_api.h>*

Mini batch used in XGBoost Data Iteration. 

### Booster

### *group* Booster

The `Booster` class is the gradient-boosted model for XGBoost. 

During training, the booster object has many caches for improved performance. In addition to gradient and prediction, it also includes runtime buffers like leaf partitions. These buffers persist with the Booster object until either [XGBoosterReset()](#group__Booster_1gae952ca519453a0219bfffcdb421608b3) is called or the booster is deleted by the [XGBoosterFree()](#group__Booster_1ga273e030407c2ab55844f59a487cb3714). 

### Functions

### int XGBoosterCreate(const [DMatrixHandle](#_CPPv413DMatrixHandle) dmats[], bst_ulong len, [BoosterHandle](#_CPPv413BoosterHandle) \*out)

Create a XGBoost learner (booster) 

* **Parameters:**
  * **dmats** – matrices that are set to be cached by the booster. 
  * **len** – length of dmats 
  * **out** – handle to the result booster
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterFree([BoosterHandle](#_CPPv413BoosterHandle) handle)

Delete the booster. 

* **Parameters:**
  **handle** – The handle to be freed.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterReset([BoosterHandle](#_CPPv413BoosterHandle) handle)

Reset the booster object to release data caches used for training. 

**Since**
: 3.0.0

* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSlice([BoosterHandle](#_CPPv413BoosterHandle) handle, int begin_layer, int end_layer, int step, [BoosterHandle](#_CPPv413BoosterHandle) \*out)

Slice a model using boosting index. The slice m:n indicates taking all trees that were fit during the boosting rounds m, (m+1), (m+2), …, (n-1). 

* **Parameters:**
  * **handle** – Booster to be sliced. 
  * **begin_layer** – start of the slice 
  * **end_layer** – end of the slice; end_layer=0 is equivalent to end_layer=num_boost_round 
  * **step** – step size of the slice 
  * **out** – Sliced booster.
* **Returns:**
  0 when success, -1 when failure happens, -2 when index is out of bound. 

### int XGBoosterBoostedRounds([BoosterHandle](#_CPPv413BoosterHandle) handle, int \*out)

Get number of boosted rounds from gradient booster. When process_type is update, this number might drop due to removed tree. 

* **Parameters:**
  * **handle** – Handle to booster. 
  * **out** – Pointer to output integer. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSetParam([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*name, const char \*value)

Set and apply one parameter as a single-element configuration batch. 

### *Deprecated:*

Prefer XGBoosterSetParams when setting multiple parameters so they are configured together.

* **Parameters:**
  * **handle** – handle 
  * **name** – parameter name 
  * **value** – value of parameter 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSetParams([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*config)

Set and apply multiple parameters as one configuration step. 

The configuration is a JSON object with a `params` array containing name-value pairs. The array is ordered and preserves repeated parameters such as `eval_metric`. A successful return means that no configuration is pending. For example: `{"params": [["tree_method", "hist"], ["eval_metric", "mae"], ["eval_metric", "rmse"]]}`.

* **Parameters:**
  * **handle** – Handle to the booster. 
  * **config** – JSON-encoded parameter batch. 
* **Returns:**
  0 when success, -1 when failure happens. 

### int XGBoosterGetNumFeature([BoosterHandle](#_CPPv413BoosterHandle) handle, bst_ulong \*out)

get number of features 

* **Parameters:**
  * **handle** – Handle to booster. 
  * **out** – number of features 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterUpdateOneIter([BoosterHandle](#_CPPv413BoosterHandle) handle, int iter, [DMatrixHandle](#_CPPv413DMatrixHandle) dtrain)

update the model in one round using dtrain 

* **Parameters:**
  * **handle** – handle 
  * **iter** – current iteration rounds 
  * **dtrain** – training data 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterBoostOneIter([BoosterHandle](#_CPPv413BoosterHandle) handle, [DMatrixHandle](#_CPPv413DMatrixHandle) dtrain, float \*grad, float \*hess, bst_ulong len)

### *Deprecated:*

since 2.1.0 

### int XGBoosterTrainOneIter([BoosterHandle](#_CPPv413BoosterHandle) handle, [DMatrixHandle](#_CPPv413DMatrixHandle) dtrain, int iter, char const \*grad, char const \*hess)

Update a model with gradient and Hessian. This is used for training with a custom objective function. 

**Since**
: 2.0.0

* **Parameters:**
  * **handle** – handle 
  * **dtrain** – The training data. 
  * **iter** – The current iteration round. When training continuation is used, the count should restart. 
  * **grad** – Json encoded \_\_(cuda)_array_interface_\_ for gradient. 
  * **hess** – Json encoded \_\_(cuda)_array_interface_\_ for Hessian.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterEvalOneIter([BoosterHandle](#_CPPv413BoosterHandle) handle, int iter, [DMatrixHandle](#_CPPv413DMatrixHandle) dmats[], const char \*evnames[], bst_ulong len, const char \*\*out_result)

get evaluation statistics for xgboost 

* **Parameters:**
  * **handle** – handle 
  * **iter** – current iteration rounds 
  * **dmats** – pointers to data to be evaluated 
  * **evnames** – pointers to names of each data 
  * **len** – length of dmats 
  * **out_result** – the string containing evaluation statistics 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterDumpModel([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*fmap, int with_stats, bst_ulong \*out_len, const char \*\*\*out_dump_array)

dump model, return array of strings representing model dump 

* **Parameters:**
  * **handle** – handle 
  * **fmap** – name to fmap can be empty string 
  * **with_stats** – whether to dump with statistics 
  * **out_len** – length of output array 
  * **out_dump_array** – pointer to hold representing dump of each model 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterDumpModelEx([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*fmap, int with_stats, const char \*format, bst_ulong \*out_len, const char \*\*\*out_dump_array)

dump model, return array of strings representing model dump 

* **Parameters:**
  * **handle** – handle 
  * **fmap** – name to fmap can be empty string 
  * **with_stats** – whether to dump with statistics 
  * **format** – the format to dump the model in 
  * **out_len** – length of output array 
  * **out_dump_array** – pointer to hold representing dump of each model 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterDumpModelWithFeatures([BoosterHandle](#_CPPv413BoosterHandle) handle, int fnum, const char \*\*fname, const char \*\*ftype, int with_stats, bst_ulong \*out_len, const char \*\*\*out_models)

dump model, return array of strings representing model dump 

* **Parameters:**
  * **handle** – handle 
  * **fnum** – number of features 
  * **fname** – names of features 
  * **ftype** – types of features 
  * **with_stats** – whether to dump with statistics 
  * **out_len** – length of output array 
  * **out_models** – pointer to hold representing dump of each model 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterDumpModelExWithFeatures([BoosterHandle](#_CPPv413BoosterHandle) handle, int fnum, const char \*\*fname, const char \*\*ftype, int with_stats, const char \*format, bst_ulong \*out_len, const char \*\*\*out_models)

dump model, return array of strings representing model dump 

* **Parameters:**
  * **handle** – handle 
  * **fnum** – number of features 
  * **fname** – names of features 
  * **ftype** – types of features 
  * **with_stats** – whether to dump with statistics 
  * **format** – the format to dump the model in 
  * **out_len** – length of output array 
  * **out_models** – pointer to hold representing dump of each model 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterGetCategories([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*config, [CategoriesHandle](#_CPPv416CategoriesHandle) \*out)

See [XGDMatrixGetCategories](#group__DMatrix_1ga285177b660f613da4c90ef2ada1f2a8f)

**Since**
: 3.2.0

#### NOTE
Experimental API, subject to change in the future. 

### int XGBoosterGetCategoriesExportToArrow([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*config, [CategoriesHandle](#_CPPv416CategoriesHandle) \*out, char const \*\*export_out)

See [XGDMatrixGetCategoriesExportToArrow](#group__DMatrix_1gae1e929c160291345563f2f11706d05f3)

**Since**
: 3.2.0

#### NOTE
Experimental API, subject to change in the future. 

### int XGBoosterGetAttr([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*key, const char \*\*out, int \*success)

Get string attribute from Booster. 

* **Parameters:**
  * **handle** – handle 
  * **key** – The key of the attribute. 
  * **out** – The result attribute, can be NULL if the attribute do not exist. 
  * **success** – Whether the result is contained in out. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSetAttr([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*key, const char \*value)

Set or delete string attribute. 

* **Parameters:**
  * **handle** – handle 
  * **key** – The key of the attribute. 
  * **value** – The value to be saved. If nullptr, the attribute would be deleted. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterGetAttrNames([BoosterHandle](#_CPPv413BoosterHandle) handle, bst_ulong \*out_len, const char \*\*\*out)

Get the names of all attribute from Booster. 

* **Parameters:**
  * **handle** – handle 
  * **out_len** – the argument to hold the output length 
  * **out** – pointer to hold the output attribute stings 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSetStrFeatureInfo([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*field, const char \*\*features, const bst_ulong size)

Set string encoded feature info in Booster, similar to the feature info in DMatrix. 

Accepted fields are:
* feature_name
* feature_type

* **Parameters:**
  * **handle** – An instance of Booster 
  * **field** – Field name 
  * **features** – Pointer to array of strings. 
  * **size** – Size of `features` pointer (number of strings passed in).
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterGetStrFeatureInfo([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*field, bst_ulong \*len, const char \*\*\*out_features)

Get string encoded feature info from Booster, similar to the feature info in DMatrix. 

Accepted field names are:
* feature_name
* feature_type

Caller is responsible for copying out the data, before the next call to any API function of XGBoost.

* **Parameters:**
  * **handle** – An instance of Booster 
  * **field** – Field name 
  * **len** – Size of output pointer `features` (number of strings returned). 
  * **out_features** – Address of a pointer to array of strings. Result is stored in thread local memory.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterFeatureScore([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*config, bst_ulong \*out_n_features, char const \*\*\*out_features, bst_ulong \*out_dim, bst_ulong const \*\*out_shape, float const \*\*out_scores)

Calculate feature scores for tree models. When used on linear model, only the `weight` importance type is defined, and output scores is a row major matrix with shape [n_features, n_classes] for multi-class model. For tree model, out_n_feature is always equal to out_n_scores and has multiple definitions of importance type. 

* **Parameters:**
  * **handle** – An instance of Booster 
  * **config** – Parameters for computing scores encoded as JSON. Accepted JSON keys are:
    * importance_type: A JSON string with following possible values:
      * ’weight’: the number of times a feature is used to split the data across all trees.
      * ’gain’: the average gain across all splits the feature is used in.
      * ’cover’: the average coverage across all splits the feature is used in.
      * ’total_gain’: the total gain across all splits the feature is used in.
      * ’total_cover’: the total coverage across all splits the feature is used in.
    * feature_map: An optional JSON string with URI or path to the feature map file.
    * feature_names: An optional JSON array with string names for each feature.
  * **out_n_features** – Length of output feature names. 
  * **out_features** – An array of string as feature names, ordered the same as output scores. 
  * **out_dim** – Dimension of output feature scores. 
  * **out_shape** – Shape of output feature scores with length of `out_dim`. 
  * **out_scores** – An array of floating point as feature scores with shape of `out_shape`.
* **Returns:**
  0 when success, -1 when failure happens 

#### Prediction

### *group* Prediction

These functions are used for running prediction and explanation algorithms. 

### Functions

### int XGBoosterPredictFromDMatrix([BoosterHandle](#_CPPv413BoosterHandle) handle, [DMatrixHandle](#_CPPv413DMatrixHandle) dmat, char const \*config, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, float const \*\*out_result)

Make prediction from DMatrix. 


“type”: [0, 6]
* 0: normal prediction
* 1: output margin
* 2: predict contribution
* 3: predict approximated contribution
* 4: predict feature interaction
* 5: deprecated, raises an error (approximated feature interaction)
* 6: predict leaf “training”: bool Whether the prediction function is used as part of a training loop. **Not used for inplace prediction**.

Prediction can be run in 2 scenarios:
1. Given data matrix X, obtain prediction y_pred from the model.
2. Obtain the prediction for computing gradients. For example, DART booster performs dropout during training, and the prediction result will be different from the one obtained by normal inference step due to dropped trees. Set training=false for the first scenario. Set training=true for the second scenario. The second scenario applies when you are defining a custom objective function. “iteration_begin”: int Beginning iteration of prediction. “iteration_end”: int End iteration of prediction. Set to 0 this will become the size of tree model (all the trees). “strict_shape”: bool Whether should we reshape the output with stricter rules. If set to true, normal/margin/contrib/interaction predict will output consistent shape disregarding the use of multi-class model, and leaf prediction will output 4-dim array representing: (n_samples, n_iterations, n_classes, n_trees_in_forest)

Example JSON input for running a normal prediction with strict output shape, 2 dim for softprob , 1 dim for others. 
```javascript
{
   "type": 0,
   "training": false,
   "iteration_begin": 0,
   "iteration_end": 0,
   "strict_shape": true
}
```

#### SEE ALSO
[XGBoosterPredictFromDense](#group__Prediction_1ga17c3224ae6e92977cbc436205d17a903) [XGBoosterPredictFromCSR](#group__Prediction_1ga636a2de725760b20cd0042487ab401cb) [XGBoosterPredictFromCudaArray](#group__Prediction_1ga0835b6c0c1b4378b231fc3d52c7f51f2) [XGBoosterPredictFromCudaColumnar](#group__Prediction_1ga36f7bc90afab54c45dc9675ab0b7a371)

* **Parameters:**
  * **handle** – Booster handle 
  * **dmat** – DMatrix handle 
  * **config** – String encoded predict configuration in JSON format, with following available fields in the JSON object:
  * **out_shape** – Shape of output prediction (copy before use). 
  * **out_dim** – Dimension of output prediction. 
  * **out_result** – Buffer storing prediction value (copy before use).
* **Returns:**
  0 when success, -1 when failure happens

### int XGBoosterPredictFromDense([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*values, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) m, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, const float \*\*out_result)

Inplace prediction from CPU dense matrix. 

#### NOTE
If the booster is configured to run on a CUDA device, XGBoost falls back to run prediction with DMatrix with a performance warning.

* **Parameters:**
  * **handle** – Booster handle. 
  * **values** – JSON encoded **array_interface** to values. 
  * **config** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. Additional fields for inplace prediction are:
    * ”missing”: float 
  * **m** – An optional (NULL if not available) proxy DMatrix instance storing meta info.
  * **out_shape** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_dim** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_result** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterPredictFromColumnar([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*values, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) m, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, const float \*\*out_result)

Inplace prediction from CPU columnar data. (Table) 

#### NOTE
If the booster is configured to run on a CUDA device, XGBoost falls back to run prediction with DMatrix with a performance warning.

* **Parameters:**
  * **handle** – Booster handle. 
  * **data** – See [XGDMatrixCreateFromColumnar](#group__DMatrix_1gad821e2318362d3ca45c5a396bea846c7) for more info. 
  * **config** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. Additional fields for inplace prediction are:
    * ”missing”: float 
  * **m** – An optional (NULL if not available) proxy DMatrix instance storing meta info.
  * **out_shape** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_dim** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_result** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterPredictFromCSR([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*indptr, char const \*indices, char const \*values, bst_ulong ncol, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) m, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, const float \*\*out_result)

Inplace prediction from CPU CSR matrix. 

#### NOTE
If the booster is configured to run on a CUDA device, XGBoost falls back to run prediction with DMatrix with a performance warning.

* **Parameters:**
  * **handle** – Booster handle. 
  * **indptr** – JSON encoded **array_interface** to row pointer in CSR. 
  * **indices** – JSON encoded **array_interface** to column indices in CSR. 
  * **values** – JSON encoded **array_interface** to values in CSR.. 
  * **ncol** – Number of features in data. 
  * **config** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. Additional fields for inplace prediction are:
    * ”missing”: float 
  * **m** – An optional (NULL if not available) proxy DMatrix instance storing meta info.
  * **out_shape** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_dim** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_result** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterPredictFromCudaArray([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*values, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) proxy, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, const float \*\*out_result)

Inplace prediction from CUDA Dense matrix (cupy in Python). 

#### NOTE
If the booster is configured to run on a CPU, XGBoost falls back to run prediction with DMatrix with a performance warning.

* **Parameters:**
  * **handle** – Booster handle 
  * **values** – JSON encoded **cuda_array_interface** to values. 
  * **config** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. Additional fields for inplace prediction are:
    * ”missing”: float 
  * **proxy** – An optional (NULL if not available) proxy DMatrix instance storing meta info. 
  * **out_shape** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_dim** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_result** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterPredictFromCudaColumnar([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*data, char const \*config, [DMatrixHandle](#_CPPv413DMatrixHandle) proxy, bst_ulong const \*\*out_shape, bst_ulong \*out_dim, const float \*\*out_result)

Inplace prediction from CUDA dense dataframe (cuDF in Python). 

#### NOTE
If the booster is configured to run on a CPU, XGBoost falls back to run prediction with DMatrix with a performance warning.

* **Parameters:**
  * **handle** – Booster handle 
  * **data** – See [XGDMatrixCreateFromColumnar](#group__DMatrix_1gad821e2318362d3ca45c5a396bea846c7) for more info. 
  * **config** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. Additional fields for inplace prediction are:
    * ”missing”: float 
  * **proxy** – An optional (NULL if not available) proxy DMatrix instance storing meta info. 
  * **out_shape** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_dim** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info. 
  * **out_result** – See [XGBoosterPredictFromDMatrix](#group__Prediction_1gaaddd1ac06e24eef88a6c08983ba2b223) for more info.
* **Returns:**
  0 when success, -1 when failure happens 

#### Serialization

### *group* Serialization

There are multiple ways to serialize a Booster object depending on the use case. 

Short note for serialization APIs. There are 3 different sets of serialization API.

* Functions with the term “Model” handles saving/loading XGBoost model like trees or linear weights. Striping out parameters configuration like training algorithms or CUDA device ID. These functions are designed to let users reuse the trained model for different tasks, examples are prediction, training continuation or model interpretation.
* Functions with the term “Config” handles save/loading configuration. It helps user to study the internal of XGBoost. Also user can use the load method for specifying parameters in a structured way. These functions were introduced in 1.0.0.
* Functions with the term “Serialization” are combination of above two. They are used in situations like check-pointing, or continuing training task in a distributed environment. In these cases the task must be carried out without any user intervention. 

### Functions

### int XGBoosterLoadModel([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*fname)

Load the model from an existing file. 

* **Parameters:**
  * **handle** – handle 
  * **fname** – File name. The string must be UTF-8 encoded.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSaveModel([BoosterHandle](#_CPPv413BoosterHandle) handle, const char \*fname)

Save the model into an existing file. 

* **Parameters:**
  * **handle** – handle 
  * **fname** – File name. The string must be UTF-8 encoded.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterLoadModelFromBuffer([BoosterHandle](#_CPPv413BoosterHandle) handle, const void \*buf, bst_ulong len)

load model from in memory buffer 

* **Parameters:**
  * **handle** – handle 
  * **buf** – pointer to the buffer 
  * **len** – the length of the buffer 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSaveModelToBuffer([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*config, bst_ulong \*out_len, char const \*\*out_dptr)

Save model into raw bytes, return header of the array. User must copy the result out, before next xgboost call. 

* **Parameters:**
  * **handle** – handle 
  * **config** – JSON encoded string storing parameters for the function. Following keys are expected in the JSON document:
    * ”format”: str
      * json: Output booster will be encoded as JSON.
      * ubj: Output booster will be encoded as Universal binary JSON. this format except for compatibility reasons. 
  * **out_len** – The argument to hold the output length 
  * **out_dptr** – The argument to hold the output data pointer
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSerializeToBuffer([BoosterHandle](#_CPPv413BoosterHandle) handle, bst_ulong \*out_len, const char \*\*out_dptr)

Memory snapshot based serialization method. Saves everything states into buffer. 

* **Parameters:**
  * **handle** – handle 
  * **out_len** – the argument to hold the output length 
  * **out_dptr** – the argument to hold the output data pointer 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterUnserializeFromBuffer([BoosterHandle](#_CPPv413BoosterHandle) handle, const void \*buf, bst_ulong len)

Memory snapshot based serialization method. Loads the buffer returned from [XGBoosterSerializeToBuffer](#group__Serialization_1gaf6ca66b82d53df2f4fa493e0109aa86e). 

* **Parameters:**
  * **handle** – handle 
  * **buf** – pointer to the buffer 
  * **len** – the length of the buffer 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterSaveJsonConfig([BoosterHandle](#_CPPv413BoosterHandle) handle, bst_ulong \*out_len, char const \*\*out_str)

Save XGBoost’s internal configuration into a JSON document. Currently the support is experimental, function signature may change in the future without notice. 

* **Parameters:**
  * **handle** – handle to Booster object. 
  * **out_len** – length of output string 
  * **out_str** – A valid pointer to array of characters. The characters array is allocated and managed by XGBoost, while pointer to that array needs to be managed by caller. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGBoosterLoadJsonConfig([BoosterHandle](#_CPPv413BoosterHandle) handle, char const \*config)

Load XGBoost’s internal configuration from a JSON document. Currently the support is experimental, function signature may change in the future without notice. 

* **Parameters:**
  * **handle** – handle to Booster object. 
  * **config** – string representation of a JSON document. 
* **Returns:**
  0 when success, -1 when failure happens 

### Collective

### *group* Collective

Experimental support for exposing internal communicator in XGBoost. 


The collective communicator in XGBoost evolved from the `rabit` project of dmlc but has changed significantly since its adoption. It consists of a tracker and a set of workers. The tracker is responsible for bootstrapping the communication group and handling centralized tasks like logging. The workers are actual communicators performing collective tasks like allreduce.

To use the collective implementation, one needs to first create a tracker with corresponding parameters, then get the arguments for workers using [XGTrackerWorkerArgs()](#group__Collective_1gaf7e22328192de039c663e5611c6c1fc5). The obtained arguments can then be passed to the [XGCommunicatorInit()](#group__Collective_1ga9d0f3cfcea059dc4b4d7496595049f4d) function. Call to [XGCommunicatorInit()](#group__Collective_1ga9d0f3cfcea059dc4b4d7496595049f4d) must be accompanied with a [XGCommunicatorFinalize()](#group__Collective_1gabc3b39b98896071c5e398b21f573856f) call for cleanups. Please note that the communicator uses `std::thread` in C++, which has undefined behavior in a C++ destructor due to the runtime shutdown sequence. It’s preferable to call [XGCommunicatorFinalize()](#group__Collective_1gabc3b39b98896071c5e398b21f573856f) before the runtime is shutting down. This requirement is similar to a Python thread or socket, which should not be relied upon in a `__del__` function.

Since it’s used as a part of XGBoost, errors will be returned when a XGBoost function is called, for instance, training a booster might return a connection error. 

#### NOTE
This is still under development.

### Typedefs

### typedef void \*TrackerHandle

Handle to the tracker. 

### Functions

### int XGTrackerCreate(char const \*config, [TrackerHandle](#_CPPv413TrackerHandle) \*handle)

Create a new tracker. 

* dmlc_communicator: String, the type of tracker to create. The only available option is `rabit`. See [TrackerHandle](#group__Collective_1gaa21c8c7fc16389e0ff426e91f2c12e68) for more info.
* n_workers: Integer, the number of workers.
* port: (Optional) Integer, the port this tracker should listen to.
* timeout: (Optional) Integer, timeout in seconds for various networking operations. Default is 300 seconds.

Some configurations are `rabit` specific:

* host: (Optional) String, Used by the the `rabit` tracker to specify the address of the host. This can be useful when the communicator cannot reliably obtain the host address.
* sortby: (Optional) Integer.
  * 0: Sort workers by their host name.
  * 1: Sort workers by task IDs.

* **Parameters:**
  * **config** – JSON encoded parameters.
  * **handle** – The handle to the created tracker.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGTrackerWorkerArgs([TrackerHandle](#_CPPv413TrackerHandle) handle, char const \*\*args)

Get the arguments needed for running workers. This should be called after [XGTrackerRun()](#group__Collective_1ga0e8655584d33a24d043bf86f597f12bf). 

* **Parameters:**
  * **handle** – The handle to the tracker. 
  * **args** – The arguments returned as a JSON document.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGTrackerRun([TrackerHandle](#_CPPv413TrackerHandle) handle, char const \*config)

Start the tracker. The tracker runs in the background and this function returns once the tracker is started. 

* **Parameters:**
  * **handle** – The handle to the tracker. 
  * **config** – Unused at the moment, preserved for the future.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGTrackerWaitFor([TrackerHandle](#_CPPv413TrackerHandle) handle, char const \*config)

Wait for the tracker to finish, should be called after [XGTrackerRun()](#group__Collective_1ga0e8655584d33a24d043bf86f597f12bf). This function will block until the tracker task is finished or timeout is reached. 

* **Parameters:**
  * **handle** – The handle to the tracker. 
  * **config** – JSON encoded configuration. No argument is required yet, preserved for the future.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGTrackerFree([TrackerHandle](#_CPPv413TrackerHandle) handle)

Free a tracker instance. This should be called after [XGTrackerWaitFor()](#group__Collective_1ga290ba5c91b485b0a4070ac838e57e0ab). If the tracker is not properly waited, this function will shutdown all connections with the tracker, potentially leading to undefined behavior. 

* **Parameters:**
  **handle** – The handle to the tracker.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorInit(char const \*config)

Initialize the collective communicator. 

Currently the communicator API is experimental, function signatures may change in the future without notice.

Call this once in the worker process before using anything. Please make sure [XGCommunicatorFinalize()](#group__Collective_1gabc3b39b98896071c5e398b21f573856f) is called after use. The initialized commuicator is a global thread-local variable.


Only applicable to the `rabit` communicator:
* dmlc_tracker_uri: Hostname or IP address of the tracker.
* dmlc_tracker_port: Port number of the tracker.
* dmlc_task_id: ID of the current task, can be used to obtain deterministic rank assignment.
* dmlc_retry: The number of retries for connection failure.
* dmlc_timeout: Timeout in seconds.
* dmlc_nccl_path: Path to the nccl shared library `libnccl.so`.

* **Parameters:**
  **config** – JSON encoded configuration. Accepted JSON keys are:
  * dmlc_communicator: The type of the communicator, this should match the tracker type.
    * rabit: Use Rabit. This is the default if the type is unspecified.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorFinalize(void)

Finalize the collective communicator. 

Call this function after you have finished all jobs.

* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorGetRank(void)

Get rank of the current process. 

* **Returns:**
  Rank of the worker. 

### int XGCommunicatorGetWorldSize(void)

Get the total number of processes. 

* **Returns:**
  Total world size. 

### int XGCommunicatorIsDistributed(void)

Get if the communicator is distributed. 

* **Returns:**
  True if the communicator is distributed. 

### int XGCommunicatorPrint(char const \*message)

Print the message to the tracker. 

This function can be used to communicate the information of the progress to the user who monitors the tracker.

* **Parameters:**
  **message** – The message to be printed. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorGetProcessorName(const char \*\*name_str)

Get the name of the processor. 

* **Parameters:**
  **name_str** – Pointer to received returned processor name. 
* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorBroadcast(void \*send_receive_buffer, size_t size, int root)

Broadcast a memory region to all others from root. This function is NOT thread-safe. 

Example: 
```default
int a = 1;
Broadcast(&a, sizeof(a), root);
```

* **Parameters:**
  * **send_receive_buffer** – Pointer to the send or receive buffer. 
  * **size** – Size of the data in bytes. 
  * **root** – The process rank to broadcast from.
* **Returns:**
  0 when success, -1 when failure happens 

### int XGCommunicatorAllreduce(void \*send_receive_buffer, size_t count, int data_type, int op)

Perform in-place allreduce. This function is NOT thread-safe. 

Example Usage: the following code gives sum of the result 
```default
enum class Op {
    kMax = 0, kMin = 1, kSum = 2, kBitwiseAND = 3, kBitwiseOR = 4, kBitwiseXOR = 5
};
std::vector<int> data(10);
...
Allreduce(data.data(), data.size(), DataType:kInt32, Op::kSum);
...
```

* **Parameters:**
  * **send_receive_buffer** – Buffer for both sending and receiving data. 
  * **count** – Number of elements to be reduced. 
  * **data_type** – Enumeration of data type, see xgboost::collective::DataType in communicator.h. 
  * **op** – Enumeration of operation type, see xgboost::collective::Operation in communicator.h.
* **Returns:**
  0 when success, -1 when failure happens
