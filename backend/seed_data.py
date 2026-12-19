# Curriculum: (level title, [lesson titles]). Lesson text lives in content/<lesson-slug>.md;
# lessons without a file are reported by the API with has_content=false.
CURRICULUM = [
 ("Level 0: Programming Prerequisites", ["Python fundamentals","Functions and OOP","Lists, dictionaries and data structures","NumPy","Pandas","Matplotlib","Data preprocessing","Jupyter Notebook"]),
 ("Level 1: Mathematical Foundations", ["Vectors and matrices","Matrix multiplication","Derivatives and partial derivatives","Chain rule","Gradients and gradient descent","Probability","Statistics","Distributions"]),
 ("Level 2: Machine Learning Foundations", ["Supervised vs unsupervised learning","Regression","Classification","Loss functions","Bias and variance","Overfitting and underfitting","Model evaluation and cross-validation","Feature engineering"]),
 ("Level 3: Neural Network Fundamentals", ["Biological vs artificial neurons","Perceptrons","Network architecture and layers","Weights and biases","Activation functions","Forward propagation","Loss calculation"]),
 ("Level 4: Core Deep Learning", ["Backpropagation","Gradient descent variants (SGD, mini-batch)","Optimizers","Learning rate, epochs and batches","Regularization and dropout","Batch normalization","Weight initialization","Hyperparameter tuning"]),
 ("Level 5: Deep Learning Frameworks", ["PyTorch tensors","Autograd","nn.Module","DataLoaders","Training loops","Saving and loading models","TensorFlow and Keras"]),
 ("Level 6: Computer Vision", ["Image processing","Convolution and pooling","CNN architectures","Transfer learning","Object detection","Image segmentation","ResNet and YOLO fundamentals"]),
 ("Level 7: Sequence Models", ["Sequential data","RNNs and vanishing gradients","LSTM and GRU","Time-series forecasting","Text classification"]),
 ("Level 8: Advanced Deep Learning", ["Attention mechanisms","Self-attention","Transformers","Positional encoding","Encoder and decoder architectures","Vision Transformers","Model optimization"]),
 ("Level 9: Generative Deep Learning", ["Autoencoders","Variational Autoencoders","GANs","Diffusion models","Evaluating generative models"]),
 ("Level 10: Modern AI and LLMs", ["LLM architecture","Tokenization and embeddings","Fine-tuning and LoRA","Quantization and inference optimization","LLM evaluation"]),
 ("Level 11: Research and Professional Engineering", ["Reading research papers","Reproducing experiments","Experiment tracking","Deployment and monitoring","MLOps and production pipelines"]),
]
CONTENT = {}  # lesson text lives in content/<lesson-slug>.md
