import numpy as np
import os
import pickle

from exercise_code.networks.layer import affine_forward, affine_backward, Sigmoid, Tanh, LeakyRelu, Relu
from exercise_code.networks.base_networks import Network


class ClassificationNet(Network):
    """
    A fully-connected classification neural network with configurable 
    activation function, number of layers, number of classes, hidden size and
    regularization strength. 
    """

    def __init__(self, activation=Sigmoid, num_layer=2,
                 input_size=3 * 32 * 32, hidden_size=100,
                 std=1e-3, num_classes=10, reg=0, **kwargs):
        """
        :param activation: choice of activation function. It should implement
            a forward() and a backward() method.
        :param num_layer: integer, number of layers. 
        :param input_size: integer, the dimension D of the input data.
        :param hidden_size: integer, the number of neurons H in the hidden layer.
        :param std: float, standard deviation used for weight initialization.
        :param num_classes: integer, number of classes.
        :param reg: float, regularization strength.
        """
        super().__init__("cifar10_classification_net")

        self.activation = activation()
        self.reg_strength = reg

        self.cache = None

        self.memory = 0
        self.memory_forward = 0
        self.memory_backward = 0
        self.num_operation = 0

        # Initialize random gaussian weights for all layers and zero bias
        self.num_layer = num_layer
        self.std = std
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.reset_weights()

    def forward(self, X):
        """
        Performs the forward pass of the model.

        :param X: Input data of shape N x D. Each X[i] is a training sample.
        :return: Predicted value for the data in X, shape N x 1
                 1-dimensional array of length N with the classification scores.
        """

        self.cache = {}
        self.reg = {}
        X = X.reshape(X.shape[0], -1)
        # Unpack variables from the params dictionary
        for i in range(self.num_layer - 1):
            W, b = self.params['W' + str(i + 1)], self.params['b' + str(i + 1)]

            # Forward i_th layer
            X, cache_affine = affine_forward(X, W, b)
            self.cache["affine" + str(i + 1)] = cache_affine

            # Activation function
            X, cache_sigmoid = self.activation.forward(X)
            self.cache["sigmoid" + str(i + 1)] = cache_sigmoid

            # Store the reg for the current W
            self.reg['W' + str(i + 1)] = np.sum(W ** 2) * self.reg_strength

        # last layer contains no activation functions
        W, b = self.params['W' + str(self.num_layer)],\
               self.params['b' + str(self.num_layer)]
        y, cache_affine = affine_forward(X, W, b)
        self.cache["affine" + str(self.num_layer)] = cache_affine
        self.reg['W' + str(self.num_layer)] = np.sum(W ** 2) * self.reg_strength

        return y

    def backward(self, dy):
        """
        Performs the backward pass of the model.

        :param dy: N x 1 array. The gradient wrt the output of the network.
        :return: Gradients of the model output wrt the model weights
        """

        # Note that last layer has no activation
        cache_affine = self.cache['affine' + str(self.num_layer)]
        dh, dW, db = affine_backward(dy, cache_affine)
        self.grads['W' + str(self.num_layer)] = \
            dW + 2 * self.reg_strength * self.params['W' + str(self.num_layer)]
        self.grads['b' + str(self.num_layer)] = db

        # The rest sandwich layers
        for i in range(self.num_layer - 2, -1, -1):
            # Unpack cache
            cache_sigmoid = self.cache['sigmoid' + str(i + 1)]
            cache_affine = self.cache['affine' + str(i + 1)]

            # Activation backward
            dh = self.activation.backward(dh, cache_sigmoid)

            # Affine backward
            dh, dW, db = affine_backward(dh, cache_affine)

            # Refresh the gradients
            self.grads['W' + str(i + 1)] = dW + 2 * self.reg_strength * \
                                           self.params['W' + str(i + 1)]
            self.grads['b' + str(i + 1)] = db

        return self.grads

    def save_model(self):
        self.eval()
        directory = 'models'
        model = {self.model_name: self}
        if not os.path.exists(directory):
            os.makedirs(directory)
        pickle.dump(model, open(directory + '/' + self.model_name + '.p', 'wb'))

    def get_dataset_prediction(self, loader):
        self.eval()
        scores = []
        labels = []
        
        for batch in loader:
            X = batch['image']
            y = batch['label']
            score = self.forward(X)
            scores.append(score)
            labels.append(y)
            
        scores = np.concatenate(scores, axis=0)
        labels = np.concatenate(labels, axis=0)

        preds = scores.argmax(axis=1)
        acc = (labels == preds).mean()

        return labels, preds, acc
    
    def eval(self):
        """sets the network in evaluation mode, i.e. only computes forward pass"""
        self.return_grad = False
        
        # Delete unnecessary caches, to mitigate a memory prolbem.
        self.reg = {}
        self.cache = {}
        
    def reset_weights(self):
        self.params = {'W1':self.std * np.random.randn(self.input_size, self.hidden_size),
                       'b1': np.zeros(self.hidden_size)}

        for i in range(self.num_layer - 2):
            self.params['W' + str(i + 2)] = self.std * np.random.randn(self.hidden_size,
                                                                  self.hidden_size)
            self.params['b' + str(i + 2)] = np.zeros(self.hidden_size)

        self.params['W' + str(self.num_layer)] = self.std * np.random.randn(self.hidden_size,
                                                                  self.num_classes)
        self.params['b' + str(self.num_layer)] = np.zeros(self.num_classes)

        self.grads = {}
        self.reg = {}
        for i in range(self.num_layer):
            self.grads['W' + str(i + 1)] = 0.0
            self.grads['b' + str(i + 1)] = 0.0
        


class MyOwnNetwork(ClassificationNet):
    """
    Your first fully owned network!
    
    MLP with He initialization, optional Batch Normalization, and Inverted Dropout.
    """

    def __init__(self, activation=LeakyRelu, num_layer=2,
                 input_size=3 * 32 * 32, hidden_size=512,
                 std=None, num_classes=10, reg=0, dropout=0.4,
                 use_batchnorm=True, **kwargs):
        self.use_batchnorm = use_batchnorm
        self.dropout = dropout
        self.bn_eps = 1e-5
        self.bn_momentum = 0.9
        self.ensemble_models = None

        super().__init__(
            activation=activation,
            num_layer=num_layer,
            input_size=input_size,
            hidden_size=hidden_size,
            std=std,
            num_classes=num_classes,
            reg=reg,
            **kwargs
        )

    @classmethod
    def from_ensemble(cls, models):
        """Wrap a list of trained MyOwnNetwork models into a single ensemble model."""
        ensemble = cls.__new__(cls)
        ensemble.model_name = "cifar10_classification_net"
        ensemble.return_grad = False
        ensemble.ensemble_models = models
        ensemble.params = {}
        ensemble.grads = {}
        ensemble.reg = {}
        ensemble.cache = {}
        ensemble.eval()
        return ensemble

    def eval(self):
        self.return_grad = False
        self.reg = {}
        self.cache = {}
        if getattr(self, "ensemble_models", None):
            for m in self.ensemble_models:
                m.eval()

    def reset_weights(self):
        self.params = {}
        self.grads = {}
        self.reg = {}
        self.bn_running = {}

        dims = [self.input_size] + [self.hidden_size] * (self.num_layer - 1) + [self.num_classes]
        for i in range(self.num_layer):
            fan_in, fan_out = dims[i], dims[i + 1]
            # Use He initialization when std is None
            layer_std = np.sqrt(2.0 / fan_in) if self.std is None else self.std
            self.params['W' + str(i + 1)] = layer_std * np.random.randn(fan_in, fan_out)
            self.params['b' + str(i + 1)] = np.zeros(fan_out)
            self.grads['W' + str(i + 1)] = 0.0
            self.grads['b' + str(i + 1)] = 0.0

            if self.use_batchnorm and i < self.num_layer - 1:
                self.params['gamma' + str(i + 1)] = np.ones(fan_out)
                self.params['beta' + str(i + 1)] = np.zeros(fan_out)
                self.grads['gamma' + str(i + 1)] = 0.0
                self.grads['beta' + str(i + 1)] = 0.0
                self.bn_running['mean' + str(i + 1)] = np.zeros(fan_out)
                self.bn_running['var' + str(i + 1)] = np.ones(fan_out)

    def _bn_forward(self, X, idx):
        gamma = self.params['gamma' + str(idx)]
        beta = self.params['beta' + str(idx)]
        if self.return_grad:
            mu = np.mean(X, axis=0)
            var = np.var(X, axis=0)
            std_inv = 1.0 / np.sqrt(var + self.bn_eps)
            x_norm = (X - mu) * std_inv
            out = gamma * x_norm + beta

            self.bn_running['mean' + str(idx)] = (
                self.bn_momentum * self.bn_running['mean' + str(idx)] + (1.0 - self.bn_momentum) * mu
            )
            self.bn_running['var' + str(idx)] = (
                self.bn_momentum * self.bn_running['var' + str(idx)] + (1.0 - self.bn_momentum) * var
            )
            cache = (x_norm, std_inv, gamma)
        else:
            x_norm = (X - self.bn_running['mean' + str(idx)]) / np.sqrt(
                self.bn_running['var' + str(idx)] + self.bn_eps
            )
            out = gamma * x_norm + beta
            cache = None
        return out, cache

    def _bn_backward(self, dout, cache):
        x_norm, std_inv, gamma = cache
        N = dout.shape[0]
        dbeta = np.sum(dout, axis=0)
        dgamma = np.sum(dout * x_norm, axis=0)
        dx_norm = dout * gamma
        dx = (std_inv / N) * (
            N * dx_norm
            - np.sum(dx_norm, axis=0)
            - x_norm * np.sum(dx_norm * x_norm, axis=0)
        )
        return dx, dgamma, dbeta

    def forward(self, X):
        if getattr(self, "ensemble_models", None):
            preds = [m.forward(X) for m in self.ensemble_models]
            return np.mean(preds, axis=0)

        self.cache = {}
        self.reg = {}
        X = X.reshape(X.shape[0], -1)

        for i in range(self.num_layer - 1):
            idx = i + 1
            W, b = self.params['W' + str(idx)], self.params['b' + str(idx)]

            # 1. Affine forward
            X, cache_affine = affine_forward(X, W, b)
            self.cache["affine" + str(idx)] = cache_affine

            # 2. BatchNorm forward
            if getattr(self, "use_batchnorm", False):
                X, cache_bn = self._bn_forward(X, idx)
                self.cache["bn" + str(idx)] = cache_bn

            # 3. Activation forward
            X, cache_act = self.activation.forward(X)
            self.cache["act" + str(idx)] = cache_act

            # 4. Inverted dropout (only active during training)
            if self.dropout > 0 and self.return_grad:
                keep_prob = 1.0 - self.dropout
                mask = (np.random.rand(*X.shape) < keep_prob) / keep_prob
                X = X * mask
                self.cache["dropout" + str(idx)] = mask

            self.reg['W' + str(idx)] = np.sum(W ** 2) * self.reg_strength

        # Last layer (no batchnorm, no activation, no dropout)
        W, b = self.params['W' + str(self.num_layer)], self.params['b' + str(self.num_layer)]
        out, cache_affine = affine_forward(X, W, b)
        self.cache["affine" + str(self.num_layer)] = cache_affine
        self.reg['W' + str(self.num_layer)] = np.sum(W ** 2) * self.reg_strength

        return out

    def backward(self, dy):
        cache_affine = self.cache['affine' + str(self.num_layer)]
        dh, dW, db = affine_backward(dy, cache_affine)
        self.grads['W' + str(self.num_layer)] = (
            dW + 2 * self.reg_strength * self.params['W' + str(self.num_layer)]
        )
        self.grads['b' + str(self.num_layer)] = db

        for i in range(self.num_layer - 2, -1, -1):
            idx = i + 1

            # 1. Dropout backward
            if self.dropout > 0 and self.return_grad:
                dh = dh * self.cache["dropout" + str(idx)]

            # 2. Activation backward
            dh = self.activation.backward(dh, self.cache["act" + str(idx)])

            # 3. BatchNorm backward
            if getattr(self, "use_batchnorm", False):
                dh, dgamma, dbeta = self._bn_backward(dh, self.cache["bn" + str(idx)])
                self.grads['gamma' + str(idx)] = dgamma
                self.grads['beta' + str(idx)] = dbeta

            # 4. Affine backward
            dh, dW, db = affine_backward(dh, self.cache["affine" + str(idx)])

            self.grads['W' + str(idx)] = (
                dW + 2 * self.reg_strength * self.params['W' + str(idx)]
            )
            self.grads['b' + str(idx)] = db

        return self.grads

