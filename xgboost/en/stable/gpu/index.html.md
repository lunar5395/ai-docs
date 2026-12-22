# XGBoost GPU Support

This page contains information about GPU algorithms supported in XGBoost.

#### NOTE
CUDA >= 12.9 is required. See [CUDA toolkit variants (Linux)](../install.html.md#wheel-cuda).

## CUDA Accelerated Tree Construction Algorithms

Most of the algorithms in XGBoost including training, prediction and evaluation can be accelerated with CUDA-capable GPUs.

### Usage

To enable GPU acceleration, specify the `device` parameter as `cuda`. In addition, the device ordinal (which GPU to use if you have multiple devices in the same node) can be specified using the `cuda:<ordinal>` syntax, where `<ordinal>` is an integer that represents the device ordinal. XGBoost defaults to 0 (the first device reported by CUDA runtime).

The GPU algorithms currently work with CLI, Python, R, and JVM packages. See [Installation Guide](../install.html.md) for details.

```rst
Python example
```

```python
params = dict()
params["device"] = "cuda"
params["tree_method"] = "hist"
Xy = xgboost.QuantileDMatrix(X, y)
xgboost.train(params, Xy)
```

```rst
With the Scikit-Learn interface
```

```python
XGBRegressor(tree_method="hist", device="cuda")
```

### GPU-Accelerated SHAP values

XGBoost uses its in-tree `QuadratureTreeSHAP` implementation for computing SHAP values
on both CPU and GPU. The GPU path uses the same Quadrature-TreeSHAP formulation described
by Wettenstein et al. (2026) for exact TreeSHAP feature attributions when the GPU is
selected.

```python
booster.set_param({"device": "cuda:0"})
shap_values = booster.predict(dtrain, pred_contribs=True)
shap_interaction_values = model.predict(dtrain, pred_interactions=True)
```

See [Use GPU to speedup SHAP value computation](../python/examples/gpu_tree_shap.html.md#sphx-glr-python-examples-gpu-tree-shap-py) for a worked example.

### Multi-node Multi-GPU Training

XGBoost supports fully distributed GPU training using [Dask](https://dask.org/), `Spark` and `PySpark`. For getting started with Dask see our tutorial [Distributed XGBoost with Dask](../tutorials/dask.html.md) and worked examples [XGBoost Dask Feature Walkthrough](../python/dask-examples/index.html.md), also Python documentation [Dask API](../python/python_api.html.md#dask-api) for complete reference. For usage with `Spark` using Scala see [XGBoost4J-Spark-GPU Tutorial](../jvm/xgboost4j_spark_gpu_tutorial.html.md). Lastly for distributed GPU training with `PySpark`, see [Distributed XGBoost with PySpark](../tutorials/spark_estimator.html.md).

### Memory usage

The following are some guidelines on the device memory usage of the `hist` tree method on GPU.

Memory inside xgboost training is generally allocated for two reasons - storing the dataset and working memory.

The dataset itself is stored on device in a compressed ELLPACK format. The ELLPACK format is a type of sparse matrix that stores elements with a constant row stride. This format is convenient for parallel computation when compared to CSR because the row index of each element is known directly from its address in memory. The disadvantage of the ELLPACK format is that it becomes less memory efficient if the maximum row length is significantly more than the average row length. Elements are quantised and stored as integers. These integers are compressed to a minimum bit length. Depending on the number of features, we usually don’t need the full range of a 32 bit integer to store elements and so compress this down. The compressed, quantised ELLPACK format will commonly use 1/4 the space of a CSR matrix stored in floating point.

Working memory is allocated inside the algorithm proportional to the number of rows to keep track of gradients, tree positions and other per row statistics. Memory is allocated for histogram bins proportional to the number of bins, number of features and nodes in the tree. For performance reasons we keep histograms in memory from previous nodes in the tree, when a certain threshold of memory usage is passed we stop doing this to conserve memory at some performance loss.

If you are getting out-of-memory errors on a big dataset, try the
[`xgboost.QuantileDMatrix`](../python/python_api.html.md#xgboost.QuantileDMatrix) first. If you have access to NVLink-C2C devices, see
[external memory version](../tutorials/external_memory.html.md). In addition,
[`inplace_predict()`](../python/python_api.html.md#xgboost.Booster.inplace_predict) should be preferred over `predict` when data
is already on GPU. Both [`xgboost.QuantileDMatrix`](../python/python_api.html.md#xgboost.QuantileDMatrix) and
[`inplace_predict()`](../python/python_api.html.md#xgboost.Booster.inplace_predict) are automatically enabled if you are using the
scikit-learn interface. Last but not least, using [`QuantileDMatrix`](../python/python_api.html.md#xgboost.QuantileDMatrix)
with a data iterator as input is a great way to increase memory capacity, see
[Demo for using data iterator with Quantile DMatrix](../python/examples/quantile_data_iterator.html.md#sphx-glr-python-examples-quantile-data-iterator-py).

### CPU-GPU Interoperability

The model can be used on any device regardless of the one used to train it. For instance, a model trained using GPU can still work on a CPU-only machine and vice versa. For more information about model serialization, see [Introduction to Model IO](../tutorials/saving_model.html.md).

### Developer notes

The application may be profiled with annotations by specifying `USE_NTVX` to cmake. Regions covered by the ‘Monitor’ class in CUDA code will automatically appear in the nsight profiler when verbosity is set to 3.

## References

[Mitchell R, Frank E. (2017) Accelerating the XGBoost algorithm using GPU computing. PeerJ Computer Science 3:e127 https://doi.org/10.7717/peerj-cs.127](https://peerj.com/articles/cs-127/)

[Lundberg SM, Erion GG, Lee S-I. (2018) Consistent Individualized Feature Attribution for Tree Ensembles. arXiv:1802.03888](https://arxiv.org/abs/1802.03888)

[Wettenstein R, Mitchell R, Yu P. (2026) Quadrature-TreeSHAP: Depth-Independent TreeSHAP and Shapley Interactions. arXiv:2605.04497](https://arxiv.org/abs/2605.04497)

[NVIDIA Parallel Forall: Gradient Boosting, Decision Trees and XGBoost with CUDA](https://devblogs.nvidia.com/parallelforall/gradient-boosting-decision-trees-xgboost-cuda/)

[Out-of-Core GPU Gradient Boosting](https://arxiv.org/abs/2005.09148)

### Contributors

Many thanks to the following contributors (alphabetical order):

* Andrey Adinets
* Jiaming Yuan
* Jonathan C. McKinney
* Matthew Jones
* Philip Cho
* Rong Ou
* Rory Mitchell
* Shankara Rao Thejaswi Nanditale
* Sriram Chandramouli
* Vinay Deshpande

Please report bugs to the XGBoost [issues list](https://github.com/dmlc/xgboost/issues).
