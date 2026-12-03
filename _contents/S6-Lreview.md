---
LOrder: 540
layout: post
exam: true
title: Final Review
lecture: S6-Review-2026Fall
lectureVersion: current
extraContent:   
notes: <a href="https://github.com/qiyanjun/2026Fall-UVA-CS-MachineLearningDeep/blob/main/Reviews/26F-Quiz-Practice-final-accumulative.pdf">Quiz Practice (cumulative)</a> + <a href="https://github.com/afshinea/stanford-cs-229-machine-learning/tree/master/en">[ML Cheatsheets]</a>
morenotes: <a href="https://qiyanjun.github.io/2026Fall-UVA-CS-MachineLearningDeep//z26fBlog/">course annoucement </a>
video: <b>Review Lecture</b> <a href="https://youtu.be/fz5ExB0XP5E" target="_blank">Original</a> · <a href="https://youtu.be/GuirQX7zSuk" target="_blank">AI-Clone</a> · <a href="https://youtu.be/VLoVWzcFYpY" target="_blank">Author-Voice</a>  |  <b>Final Review</b> <i>No original recording</i> · <a href="https://youtu.be/n0R9aKYgVo0" target="_blank">AI-Clone</a>
categories: review
tags:
- 1Basic
---


This final review lecture for UVA CS 4774 restates the course goal: students should be able to **build machine learning tools** and not only use them. It walks through the course by section. **S1** covers regression, gradient descent and model selection. **S2** goes from maximum likelihood to neural networks, then CNNs and PCA. **S3** goes from bag-of-words through RNNs and attention to the **Transformer**, pretraining and post-training (SFT, RLHF, DPO, LoRA), and using LLMs (decoding, KV cache, prompting, RAG, multimodal CLIP/VLMs). **S4** covers decision trees and ensembles. The lecture then maps everything onto the modular view of data, task, representation, score function, and search/optimization, and lists topics beyond this semester (SVM and kernels, clustering, deeper RL, LLM agents, graph and 3D data). Next it places the field in context with Pedro Domingos' **Five Tribes of Machine Learning**: Symbolists, Connectionists, Evolutionists, Bayesians, and Analogizers. It closes with final exam logistics and a study plan, explains why the exam is in person (with Bloom's taxonomy as the teaching guide), and compares the assumptions and trade-offs of different classifiers.


# Machine Learning Concepts and Tribes: A Study Guide

## Short-Answer Quiz

1. What is the fundamental difference in the process flow between traditional programming and machine learning?
2. According to the "Machine Learning in a Nutshell" slide, what are the core modules used to describe a machine learning approach?
3. Give the closed-form solution for linear regression and the gradient descent update rule. What happens if the learning rate is too large?
4. What are the key learning objectives for students in the UVA CS 4774 course, as stated in the review?
5. What is the bias-variance tradeoff, and what are two suggested remedies for addressing overfitting or underfitting?
6. Why does a bag-of-words model treat "not good" like "good", and how does attention compute its output from Q, K and V?
7. What does a causal mask do in a decoder-only Transformer?
8. Name three post-training or adaptation methods for LLMs from the review and say what each one learns from or trains.
9. How do bagging/random forests and boosting differ in which error (bias or variance) they reduce?
10. Identify the five "tribes" of machine learning as presented by Dr. Pedro Domingos, and give the key algorithm of the Connectionists and the Bayesians.

## Quiz Answer Key

1. In traditional programming, a computer takes data and an algorithm as input to produce an output. In machine learning, the computer takes data and the desired output as input and produces the algorithm/model ("Software 2.0").
2. Data, Task, Representation, Score Function, Search/Optimization, Models/Parameters, and Hardware.
3. θ* = (XᵀX)⁻¹Xᵀy; gradient descent updates θ ← θ − α∇J(θ). If the step size is too large, training diverges.
4. To be able to build a few simple machine learning / deep learning methods from scratch, and to understand a few complex machine learning methods at the source code and equation level. The overall objective is to build machine learning tools, not just use them.
5. The bias-variance tradeoff relates to underfitting and overfitting. Remedies are to control or adjust the model's complexity/capacity and to control or adjust the size of the training set (the S1 recap also lists regularizing more).
6. Bag-of-words ignores word order. Attention = softmax(QKᵀ/√d)V, with Q = XW_q, K = XW_k and V = XW_v; each row of attention weights sums to 1.
7. It lets each token attend only to earlier tokens.
8. SFT fine-tunes on instruction–response pairs; RLHF and DPO learn from human preference pairs; LoRA trains small low-rank adapters instead of all the weights.
9. Bagging and random forests average many trees, which lowers variance. Boosting (AdaBoost, gradient boosting) fits each new model to the errors so far, which lowers bias.
10. Symbolists, Connectionists, Evolutionists, Bayesians, and Analogizers. The Connectionists' key algorithm is backpropagation; the Bayesians' is probabilistic inference.

## Essay Questions

1. Compare and contrast the Symbolist and Connectionist tribes of machine learning. Discuss their philosophical origins, key algorithms, primary focus, and the historical figures associated with each movement.
2. Explain the machine learning workflow from the modular perspective presented in the course. Describe the role of each module (Data, Task, Representation, Score Function, Search/Optimization, Models/Parameters) and give examples of each from the "What we have covered for each component" table.
3. Discuss model selection and evaluation in machine learning: train/validation/test splits, K-fold cross-validation, expected prediction error, the bias-variance tradeoff, and the three diagnostic plots (loss vs. epochs, loss vs. hyperparameter values, loss vs. training size).
4. Trace how the course moved from bag-of-words to the Transformer and then to LLMs: what each step (RNN, seq2seq, attention, pretraining, post-training, RAG) fixes about the previous one.
5. Using the "Big Picture" table as a guide, analyze how the Bayesian and Analogizer tribes approach machine learning. Describe their origins and focus, and how their solutions map to the Representation and Score Function modules.

## Glossary of Key Terms

| Term | Definition |
|------|------------|
| Adaboost | A boosting algorithm developed by Robert Schapire; listed under the Symbolists' decision-tree algorithms. |
| Analogizers | One of the five tribes of machine learning, originating from psychology. They focus on similarity and use Kernel machines as their key algorithm. |
| Attention | softmax(QKᵀ/√d)V: each token takes a weighted average of value vectors, with weights from query–key similarity. Variants include self, cross, encoder-only and decoder-only. |
| Backpropagation | The chain rule applied through a network to compute gradients; the key algorithm of the Connectionist tribe. |
| Bagging / Random Forest | Averaging many trees trained on resampled data, which lowers variance. |
| Bayesians | One of the five tribes of machine learning, originating from statistics. They focus on uncertainty and use probabilistic inference as their key algorithm. |
| Bayesian Network | A probabilistic graphical model. The term was coined by Judea Pearl in 1985, using Bayes' conditioning to update information. |
| Bias and Variance Tradeoff | The balance between error from wrong assumptions (bias) and error from sensitivity to the training set (variance), which leads to underfitting or overfitting. |
| Bloom's Taxonomy | A hierarchy of cognitive learning levels, used as the course's teaching guide. |
| Boosting | Fitting each new model to the errors of the previous ones (AdaBoost, gradient boosting), which lowers bias; a strong default for tabular data. |
| C4.5 | A decision tree-building algorithm and successor to ID3, developed by Ross Quinlan in 1993. |
| Causal Mask | A mask that lets each token attend only to earlier tokens. |
| Classification | A supervised learning task where the output variable Y is discrete. |
| CLIP | A multimodal model that aligns images and text in a shared space. |
| Connectionists | One of the five tribes of machine learning, originating from neuroscience. They focus on numerical representation and credit assignment and use backpropagation as their key algorithm. |
| Convolutional Neural Networks (CNN) | Networks with local filters, weight sharing and pooling. Introduced by Yann LeCun in 1998; the first neural network successfully trained with many layers. |
| Evolutionists | One of the five tribes of machine learning, originating from evolutionary biology. They focus on structure discovery and use genetic programming as their key algorithm. |
| Generative Models (LLMs) | Models of p(X) used to generate text. |
| Genetic Programming | The key algorithm of the Evolutionist tribe of machine learning. |
| Gradient Descent (GD / SGD) | Iterative update θ ← θ − α∇J(θ); SGD and mini-batch variants take cheap, noisy steps. |
| ID3 (Iterative Dichotomiser 3) | A decision tree-building algorithm developed by Ross Quinlan in the 1980s. |
| Inverse Deduction | The key algorithm of the Symbolist tribe of machine learning. |
| K-folds Cross Validation | A technique for model selection that picks hyperparameters such as the polynomial degree, λ or k. |
| Kernel Machines | The key algorithm of the Analogizer tribe of machine learning. The Support Vector Machine (SVM) is an important example. |
| KV Cache | Storing past keys and values during decoding, trading memory for speed. |
| LoRA | Training small low-rank adapters instead of all model weights. |
| Machine Learning | A field that grew out of AI that optimizes a performance criterion using example data or past experience, aiming to generalize to unseen data. |
| PCA | Projecting data onto the directions of largest variance. |
| Probabilistic Inference | The key algorithm of the Bayesian tribe of machine learning, used for reasoning with uncertainty. |
| RAG (Retrieval-Augmented Generation) | Retrieving relevant text, then generating an answer from it. |
| Recommender Systems | An application associated with the Analogizer tribe; Matrix Factorization is an example technique. |
| Regression | A supervised learning task where the output variable Y is continuous. |
| Reinforcement Learning | A machine learning task about learning to interact with an environment. |
| Ridge / Lasso | L2 regularization shrinks weights; L1 regularization sets some weights to zero. |
| RLHF / DPO | Post-training methods that learn from human preference pairs. |
| SFT (Supervised Fine-Tuning) | Fine-tuning a pretrained model on instruction–response pairs. |
| Software 2.0 | The view that in machine learning the program (model) is produced from data and desired outputs. |
| Support Vector Machine (SVM) | An important example of kernel methods, first introduced in 1992 and popular for its success in handwritten digit recognition. |
| Symbolists | One of the five tribes of machine learning, originating from logic and philosophy. They focus on knowledge composition and use inverse deduction as their key algorithm. |
| Transformer | A stack of blocks of multi-head attention plus an MLP, with residual connections, layer norm and positional encodings. |
| Unsupervised Models | Machine learning tasks with no output variable Y, such as clustering and dimension reduction. |
