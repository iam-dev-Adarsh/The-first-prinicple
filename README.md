# First Principles

### Machine learning, rebuilt from the ground up.

Understand the ideas behind the models by deriving and implementing them yourself — one equation, one experiment, and one insight at a time.

---

## The idea

Modern machine learning can feel like a stack of black boxes. **First Principles** is a hands-on journey to open them up.

The goal is to build a growing collection of machine-learning and AI models from their mathematical foundations—not just call a library and accept its output. Each implementation should make the underlying ideas easier to see: what the model assumes, how it learns, why it works, and where it breaks.

This is a learning project in progress. The models below are a **roadmap**, not a claim that every implementation is already available.

## The principles

- **Derive before coding.** Start with the problem, assumptions, and objective.
- **Make the mechanics visible.** Implement the core math and learning procedure rather than hiding them behind a prebuilt model API.
- **Build intuition with experiments.** Use small examples and controlled changes to understand behavior.
- **Test the fundamentals.** Check numerical results, edge cases, and behavior against known examples.
- **Explain the trade-offs.** Document what a model is good at, what it assumes, and when it can fail.

## The learning path

The catalog will grow from foundational ideas toward modern architectures:

| Area | Models and concepts |
| --- | --- |
| **Classical machine learning** | Linear and logistic regression, k-nearest neighbors, naive Bayes, decision trees, random forests, support vector machines |
| **Unsupervised learning** | k-means, Gaussian mixture models, principal component analysis |
| **Neural-network foundations** | Perceptrons, multilayer networks, activation functions, loss functions, gradient descent, backpropagation |
| **Deep-learning architectures** | Convolutional networks, recurrent networks, LSTMs, GRUs, attention, transformers |
| **Generative modeling** | Autoencoders, generative adversarial networks, diffusion models, language-model building blocks |

The exact scope will evolve as the project grows. Each model should earn its place through a clear explanation and a working implementation.

## How a model should be explored

Each implementation is intended to answer a few practical questions:

1. **What problem does it solve?**
2. **What assumptions does it make?**
3. **What is the objective or learning rule?**
4. **How does the implementation map to the math?**
5. **How can we tell whether it is learning correctly?**
6. **Where does it struggle, and why?**

The emphasis is on understanding, not just producing a prediction.

## Project status

**12 models implemented and run.** Each folder carries a derivation (`CONCEPT.md`), a dependency-light implementation (`main.py`) and a captured run (`OUTPUT.md`), plus a decision-region plot where it helps.

| # | Model | Area | Folder |
| :-: | --- | --- | --- |
| 0 | Q-Learning | Reinforcement learning | [0.Q_Learning](0.Q_Learning) |
| 1 | Gradient Descent | Optimisation | [1.Gradient_Descent](1.Gradient_Descent) |
| 2 | Linear Regression | Supervised | [2.Linear_Regression](2.Linear_Regression) |
| 3 | Logistic Regression | Supervised · classification | [3.Logistic_Regression](3.Logistic_Regression) |
| 4 | Softmax Regression | Supervised · multiclass | [4.Softmax_Regression](4.Softmax_Regression) |
| 5 | K-Nearest Neighbors | Supervised | [5.K_Nearest_NeighborsSL](5.K_Nearest_NeighborsSL) |
| 6 | Decision Trees | Supervised · trees | [6.Decision_TreesSL](6.Decision_TreesSL) |
| 7 | Support Vector Machine | Supervised · margins | [7.Support_Vector_MachineSL](7.Support_Vector_MachineSL) |
| 8 | XGBoost | Supervised · boosting | [8.XG_BoostSL](8.XG_BoostSL) |
| 9 | Random Forest | Supervised · ensembles | [9.Random_ForestSL](9.Random_ForestSL) |
| 10 | Naive Bayes | Supervised · probabilistic | [10.Naive_BayesSL](10.Naive_BayesSL) |
| 11 | K-Means | Unsupervised · clustering | [11.K-Means_USL](11.K-Means_USL) |

### Next on the path

- [ ] Gaussian mixture models, PCA
- [ ] Perceptron → multilayer network → backpropagation
- [ ] Attention, then a small transformer
- [ ] A generative model (VAE or diffusion)

### Run any model

```bash
python 3.Logistic_Regression/main.py
```

Each script uses only NumPy (plus Matplotlib for plots) — no `sklearn.fit()` anywhere.


## Join the journey

Curious about a particular model, derivation, or experiment? Open an issue to suggest what to explore next, or contribute an implementation or explanation. Clear reasoning and small, testable steps are always welcome.

---

**Don't just use the model. Understand how it came to be.**

## Contact

- GitHub: [@iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)
- Email: [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)
