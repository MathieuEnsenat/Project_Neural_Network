import numpy as np

class NeuralNetwork:
    def __init__(self, layers: list, learning_rate: float, seed: int | None = None):
        self.layers = layers
        self.n_layers = len(layers) - 1         
        self.lr = learning_rate
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.W = [rng.standard_normal((layers[i], layers[i + 1])) * np.sqrt(2 / layers[i])
                  for i in range(self.n_layers)]
        self.b = [np.zeros((1, layers[i + 1])) for i in range(self.n_layers)]
        self.loss_path_training = []
        self.loss_path_testing = []

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)    
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _forward(self, X):
        a, z = [X], []                           
        for l in range(self.n_layers):
            z_l = a[-1] @ self.W[l] + self.b[l]
            z.append(z_l)
            last = (l == self.n_layers - 1)
            a.append(self._softmax(z_l) if last else np.maximum(0.0, z_l))
        return z, a

    def _backward(self, z, a, Y):
        m = Y.shape[0]
        dZ = (a[-1] - Y) / m                    
        for l in reversed(range(self.n_layers)):
            dW = a[l].T @ dZ
            db = dZ.sum(axis=0, keepdims=True)
            if l > 0:                           
                dZ = (dZ @ self.W[l].T) * (z[l - 1] > 0)
            self.W[l] -= self.lr * dW
            self.b[l] -= self.lr * db

    def training(self, X, Y, epochs: int, batch_size: int = 32,X_test=None,Y_test=None):
        n = len(X)                               
        for _ in range(epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, batch_size):
                batch = idx[s:s + batch_size]
                z, a = self._forward(X[batch])
                self._backward(z, a, Y[batch])
            _, a = self._forward(X)
            self.loss_path_training.append(-np.mean(np.sum(Y * np.log(a[-1] + 1e-12), axis=1)))
            if X_test is not None and Y_test is not None:
                _, a_test = self._forward(X_test)
                self.loss_path_testing.append(-np.mean(np.sum(Y_test * np.log(a_test[-1] + 1e-12), axis=1)))
                
    def predict(self, X):
        _, a = self._forward(X)
        return np.argmax(a[-1], axis=1)
        
    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)
