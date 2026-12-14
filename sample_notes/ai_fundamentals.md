# AI Fundamentals - Sample Study Notes

> Sample notes included with the AI Study Assistant demo so it works out of
> the box. Replace them with your own course notes (.txt, .md or .pdf).

## What is Artificial Intelligence?

Artificial Intelligence (AI) is the branch of computer science that builds
systems able to perform tasks that normally need human intelligence, such as
understanding language, recognising images, and making decisions. AI is a
broad field: it includes search algorithms, knowledge representation, machine
learning, and deep learning. A system does not need to "think" like a human
to be useful; it needs to behave intelligently on the task it was built for.

## Machine Learning vs Deep Learning

Machine learning is a subset of AI where a model learns patterns from data
instead of following hand-written rules. Deep learning is a subset of machine
learning that uses large neural networks with many layers. Deep learning
usually needs more data and more computing power, but it can learn useful
features automatically from raw inputs such as images and audio, whereas
classic machine learning often needs features designed by a human.

## What is a Neural Network?

A neural network is a model made of connected units called neurons, organised
in layers. Each connection has a weight, and each neuron applies an
activation function such as ReLU to its weighted input sum. During training,
the network compares its prediction with the correct answer, measures the
error with a loss function, and adjusts the weights using backpropagation and
gradient descent. Input layers receive the data, hidden layers transform it,
and the output layer produces the final prediction.

## Supervised, Unsupervised and Reinforcement Learning

In supervised learning, the model trains on labelled examples, for instance
emails marked as spam or not spam, and learns to predict the label for new
examples. Classification predicts a category, while regression predicts a
number. In unsupervised learning there are no labels, so the model looks for
structure, for example grouping similar customers with clustering. In
reinforcement learning, an agent learns by trial and error: it takes actions
in an environment and receives rewards or penalties, aiming to maximise the
total reward over time.

## Natural Language Processing

Natural Language Processing (NLP) lets computers work with human language.
Common NLP tasks include text classification, sentiment analysis, machine
translation, question answering, and summarisation. Before modelling, text is
usually cleaned and split into tokens. Words can then be represented as
numbers using methods such as bag of words, TF-IDF, or learned embeddings
that place similar words close together in a vector space.

## Computer Vision

Computer vision teaches computers to interpret images and video. Typical
tasks are image classification (what is in the image), object detection
(where each object is, drawn with bounding boxes), and segmentation (which
pixels belong to each object). Convolutional neural networks are widely used
for vision because their filters can learn edges, textures, and shapes
directly from pixels.
