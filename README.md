# Deep Learning (University of Copenhagen, 2025)

My solutions to the four assignments in the Deep Learning course at the University of Copenhagen
(autumn 2025). Each assignment is a set of Jupyter notebooks in PyTorch, with the outputs kept so the
results can be read without running anything.

**Tech:** Python, PyTorch, torchvision, Hugging Face Transformers and Datasets, Segment Anything,
Weights & Biases, NumPy, SciPy, scikit-learn, Matplotlib

## Assignments

| Folder | Topic | What I did |
|---|---|---|
| `assignment-1` | Neural networks from scratch | Built automatic differentiation and a small neural network library by hand (nanograd style), worked through backpropagation on paper, and trained feedforward networks in PyTorch with hyperparameter sweeps tracked in Weights & Biases |
| `assignment-2` | Representation learning on MNIST | Feedforward classifier, an autoencoder compared with PCA (reconstructions and latent space plots), and a variational autoencoder (reparameterisation trick, ELBO loss, sampling new digits) |
| `assignment-3` | Pretrained models | Fine-tuned BERT (`bert-base-uncased`) to classify AG News articles and plotted its attention maps before and after fine-tuning (`results/`); segmented lungs in chest X-rays with Meta's Segment Anything Model |
| `assignment-4` | Generative models | A hierarchical VAE on MNIST, and generative modelling with an ordinary (ODE) and a stochastic (SDE) differential equation |

## Running the notebooks

```bash
pip install torch torchvision transformers datasets segment-anything wandb numpy scipy scikit-learn matplotlib networkx torchsummary
jupyter lab
```

MNIST and AG News download automatically the first time. The Segment Anything notebook downloads the model
weights and the X-ray data itself. A GPU helps for assignments 3 and 4 but is not required for the rest.

## Credits

The notebooks are the course's assignment notebooks, which I completed. The original exercise text and
starter code are by the course staff at DIKU (among others Jon Sporring and Jakob Ambsdorf), and the
backpropagation notebook is adapted from DTU's
[02456 Deep Learning](https://github.com/DeepLearningDTU/02456-deep-learning-with-PyTorch) course.
