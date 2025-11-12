
import onnx
import numpy as np

ModelInitializer = np.ndarray  # または適切な型を指定する

def get_static_model_initializer(model_path : str) -> ModelInitializer:
	model = onnx.load(model_path)
	return onnx.numpy_helper.to_array(model.graph.initializer[-1])