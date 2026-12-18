import mlx.core as mx

class Activation:
   
   @staticmethod
   def relu( Z: mx.array) -> mx.array:
      return mx.maximum(0.0, Z)
      
   @staticmethod
   def relu_derivative(Z: mx.array) -> mx.array:
      return mx.where(Z > 0.0, 1.0, 0.0)

   @staticmethod
   def sigmoid(Z: mx.array) -> mx.array:
      return mx.sigmoid(Z)

   @staticmethod
   def sigmoid_derivative(Z: mx.array) -> mx.array:
      s = Activation.sigmoid(Z)
      return s * (1.0 - s)
   
   @staticmethod
   def softmax(Z: mx.array) -> mx.array:
      if Z.ndim == 1:
         exp_Z = mx.exp(Z - mx.max(Z))
         return exp_Z / mx.sum(exp_Z)
      exp_Z = mx.exp(Z - mx.max(Z, axis=1, keepdims=True))
      return exp_Z / mx.sum(exp_Z, axis=1, keepdims=True)

   @staticmethod
   def softmax_derivative(Z: mx.array) -> mx.array:
      s = Activation.softmax(Z)
      return s * (1.0 - s)
   
   @staticmethod
   def argmax(Z: mx.array) -> mx.array:
      if Z.ndim == 1:
         return mx.argmax(Z, axis=0)
      return mx.argmax(Z, axis=1)