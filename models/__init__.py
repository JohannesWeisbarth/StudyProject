"""The models that train_curve_interpolation.py and train_plot_prediction.py train, each a torch.nn.Module. How a model is
trained is train_model in training.py."""
from models.parameterized_exponential import ParameterizedExponential

# The models by their name, which is the --model argument of the training scripts and the folder of their results. Every
# model is built from the training curves.
MODELS = {"parameterized_exponential": ParameterizedExponential}
