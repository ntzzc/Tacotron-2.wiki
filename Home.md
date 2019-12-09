In this section, we will cover the overall architecture of the feature prediction network and show explicitly how the model works for both training and synthesis times.


<p align="center">
  <img src="https://preview.ibb.co/bU8sLS/Tacotron_2_Architecture.png"/>
</p>


The Feature prediction network is a sequence-to-sequence model with attention. Encoder, Decoder and Attention mechanism are all customized compared to a basic sequence-to-sequence architecture composed only of recurrent layers.

## **Encoder-Decoder Architecture:**

In a sequence-to-sequence scenario, where inputs and outputs are both sequences, encoder-decoder architecture is usually the way to go for Neural Networks.

<p align="center">
  <img src="https://preview.ibb.co/ndEbvS/CovUd.png"/>
</p>

In the original encoder-decoder framework, an encoder reads an input sequence (or sentence) and compresses it to a "thought vector" of **fixed length**. The decoder is then trained to predict the output sequence one step at a time using the hidden thought vector.
The most common approach is to use RNNs for both the encoder and the decoder. 

Due to the limited amount of compressed information the encoder can store in a fixed length context vector, Attention mechanism was introduced by [Bahdanau et Al.](https://arxiv.org/pdf/1409.0473.pdf). Typically, attention is an attempt to free the encoder from the burden of summarizing the entire input sequence in a fixed length context vector. Instead, the encoder maps the input sequence to a series of **annotations** with the same length as the input sequence and the decoder will learn to "Attend" to different parts of these annotations while generating the output sequence. We will discuss this main concept in-depth a bit later and especially in the Attention section.

## **Encoder:**

In Tacotron-2, the encoder maps an input sentence <a href="https://www.codecogs.com/eqnedit.php?latex=X&space;=&space;\{X_1,&space;X_2,&space;...,&space;X_{T_x}\}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X&space;=&space;\{X_1,&space;X_2,&space;...,&space;X_{T_x}\}" title="X = \{X_1, X_2, ..., X_{T_x}\}" /></a> to a series of annotations also called **encoder hidden states** <a href="https://www.codecogs.com/eqnedit.php?latex=H&space;=&space;\{H_1,&space;H_2,&space;...,&space;H_{T_x}\}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H&space;=&space;\{H_1,&space;H_2,&space;...,&space;H_{T_x}\}" title="H = \{H_1, H_2, ..., H_{T_x}\}" /></a>. Note that both sequences have the exact same length. i.e: The encoder outputs a series of annotations, where each annotation <a href="https://www.codecogs.com/eqnedit.php?latex=H_i" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_i" title="H_i" /></a> contains information about the equivalent <a href="https://www.codecogs.com/eqnedit.php?latex=X_i" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X_i" title="X_i" /></a> token in input sequence <a href="https://www.codecogs.com/eqnedit.php?latex=X" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X" title="X" /></a> with respect to its neighboring tokens <a href="https://www.codecogs.com/eqnedit.php?latex=X_j;&space;\forall&space;j\neq&space;i" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X_j;&space;\forall&space;j\neq&space;i" title="X_j; \forall j\neq i" /></a>.

In T2, each input token <a href="https://www.codecogs.com/eqnedit.php?latex=X_i" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X_i" title="X_i" /></a> is equivalent to a character. T2 encoder is a block of 3 Convolutional Layers followed by a bi-directional LSTM layer.
Just like for image processing, convolutional layers are useful to represent local correlations between inputs (local correlations between characters for our case) by extracting **feature maps** useful for RNN modeling of sequences.i.e: The use of these convolutional layers gives T2 gives the model a long-term context like N-grams. For example, consider these words: **Floor and Flour**.

Despite having the same first letters, Floor and Flour are pronounced very differently, and in order to pronounce them correctly, we humans take into consideration the **u** in Flour. At this point, one might say that using an RNN should be enough to capture such details since RNN have proved to be effective at capturing time correlation in data. This is probably True for small-range correlations since it's in practice a little hard to capture long term dependency.
The use of convolutions also makes the model more robust to words with silent characters (e.g: "k" in "know" or "d" in "django". I had to do this one, I just had to :) ).

In order to capture a longer-term context, instead of directly feeding the embedded characters to some RNN, we first extract N-grams using convolutional layers and feed the output features to a RNN. By feeding n-grams to the RNN, T2 encoder is able to better capture the long term dependency between characters of input sequences. Tacotron-2 is thus even capable of capturing sentence context to differentiate past from present forms of words. ("reads" vs "has read")

From a mathematical point of view, consider we have an input sequence <a href="https://www.codecogs.com/eqnedit.php?latex=X" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X" title="X" /></a> from which we extract encoder outputs <a href="https://www.codecogs.com/eqnedit.php?latex=H" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H" title="H" /></a>:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=X&space;=&space;(X_{1},...,X_{T_{x}}),&space;X_{i}&space;\in&space;\mathbb{R}^{K_{x}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X&space;=&space;(X_{1},...,X_{T_{x}}),&space;X_{i}&space;\in&space;\mathbb{R}^{K_{x}}" title="X = (X_{1},...,X_{T_{x}}), X_{i} \in \mathbb{R}^{K_{x}}" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=H&space;=&space;(H_{1},...,H_{T_{x}}),&space;H_{i}&space;\in&space;\mathbb{R}^{K_{x}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H&space;=&space;(H_{1},...,H_{T_{x}}),&space;H_{i}&space;\in&space;\mathbb{R}^{K_{x}}" title="H = (H_{1},...,H_{T_{x}}), H_{i} \in \mathbb{R}^{K_{x}}" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex={K_{x}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{K_{x}}" title="{K_{x}}" /></a> is the vocabulary size (space of available tokens: characters + symbols) of input tokens and <a href="https://www.codecogs.com/eqnedit.php?latex=T_{x}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?T_{x}" title="T_{x}" /></a> is the length of the input sequence.

We first compute the encoder convolutional features <a href="https://www.codecogs.com/eqnedit.php?latex=f_{e}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{e}" title="f_{e}" /></a> by convolving **embedded** character inputs with the consecutive convolution filters <a href="https://www.codecogs.com/eqnedit.php?latex=F_{1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?F_{1}" title="F_{1}" /></a>, <a href="https://www.codecogs.com/eqnedit.php?latex=F_{2}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?F_{2}" title="F_{2}" /></a> and <a href="https://www.codecogs.com/eqnedit.php?latex=F_{3}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?F_{3}" title="F_{3}" /></a> and applying a **relu** non linearity at each convolutional layer. (<a href="https://www.codecogs.com/eqnedit.php?latex=\overline{E}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\overline{E}" title="\overline{E}" /></a> stands for embeddings).

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=f_{e,&space;i}&space;=&space;Relu(F_{3}&space;\ast&space;Relu(F_{2}&space;\ast&space;Relu(F_{1}&space;\ast&space;\overline{E}X)))" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{e,&space;i}&space;=&space;Relu(F_{3}&space;\ast&space;Relu(F_{2}&space;\ast&space;Relu(F_{1}&space;\ast&space;\overline{E}X)))" title="f_{e, i} = Relu(F_{3} \ast Relu(F_{2} \ast Relu(F_{1} \ast \overline{E}X)))" /></a>
</p>

Next these features are fed to a bi-directional LSTM Cell to generate the hidden encoder outputs <a href="https://www.codecogs.com/eqnedit.php?latex=H" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H" title="H" /></a>:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=H&space;=&space;EncoderRecurrency(f_{e})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H&space;=&space;EncoderRecurrency(f_{e})" title="H = EncoderRecurrency(f_{e})" /></a>
</p>

The use of bi-directional RNN ensures that the model "reads" the input sequence not only from left to right, but also from right to left, which gives it information about the "past and future" of each input character. In this way, the annotation <a href="https://www.codecogs.com/eqnedit.php?latex=H_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{j}" title="H_{j}" /></a> contains the summaries of both the preceding words and the following words. Due to the tendency of RNNs to better
represent recent inputs, the annotation <a href="https://www.codecogs.com/eqnedit.php?latex=H_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{j}" title="H_{j}" /></a> will be focused on the words around <a href="https://www.codecogs.com/eqnedit.php?latex=X_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X_{j}" title="X_{j}" /></a>.

A bidirectional RNN is consisted of two independant RNNs, a forward RNN <a href="https://www.codecogs.com/eqnedit.php?latex=\overrightarrow{f}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\overrightarrow{f}" title="\overrightarrow{f}" /></a> which reads the input sequence in order (from <a href="https://www.codecogs.com/eqnedit.php?latex=f_{1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{1}" title="f_{1}" /></a> to <a href="https://www.codecogs.com/eqnedit.php?latex=f_{T_{x}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{T_{x}}" title="f_{T_{x}}" /></a>) and a backward RNN <a href="https://www.codecogs.com/eqnedit.php?latex=\overleftarrow{f}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\overleftarrow{f}" title="\overleftarrow{f}" /></a> which reads the input sequence in reverse order (from <a href="https://www.codecogs.com/eqnedit.php?latex=f_{T_{x}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{T_{x}}" title="f_{T_{x}}" /></a> to <a href="https://www.codecogs.com/eqnedit.php?latex=f_{1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{1}" title="f_{1}" /></a>). Their respective outputs are <a href="https://www.codecogs.com/eqnedit.php?latex=(\overrightarrow{H_{1}},...,\overrightarrow{H_{T_{x}}})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?(\overrightarrow{H_{1}},...,\overrightarrow{H_{T_{x}}})" title="(\overrightarrow{H_{1}},...,\overrightarrow{H_{T_{x}}})" /></a> and <a href="https://www.codecogs.com/eqnedit.php?latex=(\overleftarrow{H_{1}},...,\overleftarrow{H_{T_{x}}})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?(\overleftarrow{H_{1}},...,\overleftarrow{H_{T_{x}}})" title="(\overleftarrow{H_{1}},...,\overleftarrow{H_{T_{x}}})" /></a>.

The final encoder outputs <a href="https://www.codecogs.com/eqnedit.php?latex=H&space;=&space;(H_{1},...,H_{T_{x}})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H&space;=&space;(H_{1},...,H_{T_{x}})" title="H = (H_{1},...,H_{T_{x}})" /></a> are the concatenation of the forward and backward hidden states:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=H_{i}&space;=&space;\begin{bmatrix}&space;\overrightarrow{H_{i}}\\&space;\overleftarrow{H_{i}}&space;\end{bmatrix}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{i}&space;=&space;\begin{bmatrix}&space;\overrightarrow{H_{i}}\\&space;\overleftarrow{H_{i}}&space;\end{bmatrix}" title="H_{i} = \begin{bmatrix} \overrightarrow{H_{i}}\\ \overleftarrow{H_{i}} \end{bmatrix}" /></a>
</p>

<a href="https://www.codecogs.com/eqnedit.php?latex=\overrightarrow{f}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\overrightarrow{f}" title="\overrightarrow{f}" /></a> and <a href="https://www.codecogs.com/eqnedit.php?latex=\overleftarrow{f}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\overleftarrow{f}" title="\overleftarrow{f}" /></a> functions are LSTM Cells which can be described as follows:

<p align="center">
  <img src="http://www.stratio.com/wp-content/uploads/2017/10/6-1.jpg"/>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=h_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{t}" title="h_{t}" /></a> is the hidden state at time t, <a href="https://www.codecogs.com/eqnedit.php?latex=C_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?C_{t}" title="C_{t}" /></a> is the cell state at time t, <a href="https://www.codecogs.com/eqnedit.php?latex=X_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?X_{t}" title="X_{t}" /></a> is the hidden state of the previous layer at time t or <a href="https://www.codecogs.com/eqnedit.php?latex=input_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?input_{t}" title="input_{t}" /></a> for the first layer, and <a href="https://www.codecogs.com/eqnedit.php?latex=i_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?i_{t}" title="i_{t}" /></a>, <a href="https://www.codecogs.com/eqnedit.php?latex=f_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{t}" title="f_{t}" /></a>, <a href="https://www.codecogs.com/eqnedit.php?latex=c_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{t}" title="c_{t}" /></a>, <a href="https://www.codecogs.com/eqnedit.php?latex=o_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?o_{t}" title="o_{t}" /></a> are the input, forget, cell, and out gates, respectively. σ is the sigmoid function and green squares represent linear transformations followed by the equivalent activation function.

Mathematically speaking, LSTM Cells can be expressed as follows:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=i_{t}&space;=&space;\sigma(W_{ii}x_{t}&space;&plus;&space;b_{ii}&space;&plus;&space;W_{hi}h_{(t-1)}&space;&plus;&space;b_{hi})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?i_{t}&space;=&space;\sigma(W_{ii}x_{t}&space;&plus;&space;b_{ii}&space;&plus;&space;W_{hi}h_{(t-1)}&space;&plus;&space;b_{hi})" title="i_{t} = \sigma(W_{ii}x_{t} + b_{ii} + W_{hi}h_{(t-1)} + b_{hi})" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=f_{t}&space;=&space;\sigma(W_{if}x_{t}&space;&plus;&space;b_{if}&space;&plus;&space;W_{hf}h_{(t-1)}&space;&plus;&space;b_{hf})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{t}&space;=&space;\sigma(W_{if}x_{t}&space;&plus;&space;b_{if}&space;&plus;&space;W_{hf}h_{(t-1)}&space;&plus;&space;b_{hf})" title="f_{t} = \sigma(W_{if}x_{t} + b_{if} + W_{hf}h_{(t-1)} + b_{hf})" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=c_{t}&space;=&space;tanh(W_{ic}x_{t}&space;&plus;&space;b_{ic}&space;&plus;&space;W_{hc}h_{(t-1)}&space;&plus;&space;b_{hc})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{t}&space;=&space;tanh(W_{ic}x_{t}&space;&plus;&space;b_{ic}&space;&plus;&space;W_{hc}h_{(t-1)}&space;&plus;&space;b_{hc})" title="c_{t} = tanh(W_{ic}x_{t} + b_{ic} + W_{hc}h_{(t-1)} + b_{hc})" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=o_{t}&space;=&space;\sigma(W_{io}x_{t}&space;&plus;&space;b_{io}&space;&plus;&space;W_{ho}h_{(t-1)}&space;&plus;&space;b_{ho})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?o_{t}&space;=&space;\sigma(W_{io}x_{t}&space;&plus;&space;b_{io}&space;&plus;&space;W_{ho}h_{(t-1)}&space;&plus;&space;b_{ho})" title="o_{t} = \sigma(W_{io}x_{t} + b_{io} + W_{ho}h_{(t-1)} + b_{ho})" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=C_{t}&space;=&space;f_{t}C_{(t-1)}&space;&plus;&space;i_{t}&space;c_{t}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?C_{t}&space;=&space;f_{t}C_{(t-1)}&space;&plus;&space;i_{t}&space;c_{t}" title="C_{t} = f_{t}C_{(t-1)} + i_{t} c_{t}" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=h_{t}&space;=&space;o_{t}\&space;tanh(C_{t})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{t}&space;=&space;o_{t}\&space;tanh(C_{t})" title="h_{t} = o_{t}\ tanh(C_{t})" /></a>
</p>

In T2, once the encoder outputs (hidden states) are generated, we feed them to an **attention network** that consumes these hidden states to generate the **context vector**.

In contrast to Tacotron-1 original encoder made of a **prenet+CBHG block**, T2 encoder can be thought of as a large scale **simplification ** of its predecessor. If we look closer, T2 encoder is typically an over-simplified CBHG block where we swap the convolution bank, projections and the highwaynet with a stack of 3 simple convolutions with relu activations. Experiments on switching T2 encoder with T1 encoder and vice-versa show very similar results which suggests that T2 encoder allows for the **same performance** capabilities with **less computation complexity**.


## **Attention Mechanism:**

Let's start by discussing Attention in Encoder-Decoder architectures in general.

When introduced by [Bahdanau et Al.(2015)](https://arxiv.org/pdf/1409.0473.pdf), attention was mainly explained as a direct link between encoder-decoder inputs and outputs. In other words, Attention is a mechanism meant to link decoder outputs to the encoder outputs. Since the output sequence is generated one output at a time, attention would allow the decoder to "attend" or "pay attention" to parts of the inputs that are most relevant for the present output. It's always easier to understand with diagrams, especially since the attention mechanism introduced by Bahdanau is very intuitive and easy to visualize:

<p align="center">
  <img src="https://image.ibb.co/dfQmx7/align.png"/>
</p>

As illustrated in this figure, which is a neural machine translation example, Attention (Alignments) is a direct link between generated decoder outputs and encoder outputs, which in a sense, gives a correlation between outputs and inputs of the encoder-decoder network.
Orange Colored cells represent the highest values from the alignment matrix. In the example given in the previous figure, one might notice that "Cat" is linked with "Chat", which is the French word for Cat.

By adding a small **Attention Network**, which is typically a parallel multilayer feed forward network, the decoder learns not only to predict outputs one at a time, but also learns to align outputs with corresponding inputs. By learning the attention, the model is no longer forced to decode sequences using a small **compressed fixed length** thought vector as the traditional approach is very ineffective for long sequences (In our T2 case, without attention mechanism, the model wouldn't read long sentences correctly).

Let's have some in-depth look at these attention mechanisms through its evolution through history until we reach the custom Attention we use in Tacotron-2. Please note that, due to the context of our work, I will only present Bahdanau (additive) style attention. For the interested, you can find Luong (multiplicative) style attention [explained here](https://github.com/tensorflow/nmt/#background-on-the-attention-mechanism).

#### [Content based attention](https://arxiv.org/pdf/1409.0473.pdf):

In order for the decoder to map each decoding step to an input token, we need to compute some **context vector** , also called **attention vector** at each decoding step. We will start calling the **context vector** computed at step i <a href="https://www.codecogs.com/eqnedit.php?latex=c_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{i}" title="c_{i}" /></a>.

In the original Attention introduced by Bahdanau et Al., the context vector <a href="https://www.codecogs.com/eqnedit.php?latex=c_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{i}" title="c_{i}" /></a> is computed as weighted sum of the encoder annotations <a href="https://www.codecogs.com/eqnedit.php?latex=h_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{j}" title="h_{j}" /></a> or as previously named <a href="https://www.codecogs.com/eqnedit.php?latex=H_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?H_{j}" title="H_{j}" /></a>.

Mathematically speaking:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=c_{i}&space;=&space;\sum_{j=1}^{T_{x}}&space;\alpha_{ij}&space;h_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{i}&space;=&space;\sum_{j=1}^{T_{x}}&space;\alpha_{ij}&space;h_{j}" title="c_{i} = \sum_{j=1}^{T_{x}} \alpha_{ij} h_{j}" /></a>.
</p> 

where <a href="https://www.codecogs.com/eqnedit.php?latex=\alpha_{ij}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\alpha_{ij}" title="\alpha_{ij}" /></a> is called **alignments** or **attention weights**.

From the above equation, we can instantly notice that the context vector is computed with respect to all encoder outputs in an attempt to determine the most important ones. The question that remains is, how do we compute these alignments.

Here is where different attention mechanisms start diverging. We sometimes hear about soft or hard attention, or even monotonic attention. In this documentation I will only talk about soft attention.

As suggested by the name, we compute soft alignments between decoder outputs and encoder outputs. With soft alignments comes **softmax** that we use in the computation of attention weights:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=\alpha_{ij}&space;=&space;\frac{exp(e_{ij})}{\sum_{k=1}^{T_{x}}exp(e_{ik})}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\alpha_{ij}&space;=&space;\frac{exp(e_{ij})}{\sum_{k=1}^{T_{x}}exp(e_{ik})}" title="\alpha_{ij} = \frac{exp(e_{ij})}{\sum_{k=1}^{T_{x}}exp(e_{ik})}" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}" title="e_{ij}" /></a> is a score usually called **energy**. The computation of this energy also differs between Bahdanau and Luong works, and even between different types of attention (**content-based**, **location-based** and **hybrid** attention).

Let's start with the most basic one, the content-based attention:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;score(s_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W_{a}&space;s_{i-1}&space;&plus;&space;U_{a}&space;h_{j})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;score(s_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W_{a}&space;s_{i-1}&space;&plus;&space;U_{a}&space;h_{j})" title="e_{ij} = score(s_{i-1}, h_{j}) = v{_{a}}^{T}\ tanh(W_{a} s_{i-1} + U_{a} h_{j})" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=s_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?s_{i-1}" title="s_{i-1}" /></a> is the decoder hidden states (outputs) from previous time step, <a href="https://www.codecogs.com/eqnedit.php?latex=h_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{j}" title="h_{j}" /></a> is the encoder hidden state j, <a href="https://www.codecogs.com/eqnedit.php?latex=W_{a}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?W_{a}" title="W_{a}" /></a>, <a href="https://www.codecogs.com/eqnedit.php?latex=U_{a}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?U_{a}" title="U_{a}" /></a> and <a href="https://www.codecogs.com/eqnedit.php?latex=v_{a}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?v_{a}" title="v_{a}" /></a> are the weights matrices to be learned. Since <a href="https://www.codecogs.com/eqnedit.php?latex=U_{a}&space;h_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?U_{a}&space;h_{j}" title="U_{a} h_{j}" /></a> is independent from the decoding step i, we can pre-compute it in advance.

The content based attention proved to give the ability to link different outputs with the corresponding input tokens independently of their location. In our example of Tacotron-2, using the content based attention would teach the model to look at most if not all "s" characters when outputting Mel spectrogram frames corresponding to an "s". This is obviously not how we humans read sentences so it's most probably not the best way to go.

#### Location based attention used by [Alex Graves (2013)](https://arxiv.org/pdf/1308.0850.pdf):

The only difference between location-based attention and content-based attention is the way the network does the scoring <a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}" title="e_{ij}" /></a>:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;score(\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;h_{j}&space;&plus;&space;U&space;f_{i,j})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;score(\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;h_{j}&space;&plus;&space;U&space;f_{i,j})" title="e_{ij} = score(\alpha_{i-1}, h_{j}) = v{_{a}}^{T}\ tanh(W h_{j} + U f_{i,j})" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=f_{i,j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{i,j}" title="f_{i,j}" /></a> are location features computed by convolving previous alignments <a href="https://www.codecogs.com/eqnedit.php?latex=\alpha_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\alpha_{i-1}" title="\alpha_{i-1}" /></a> with convolution filters F (passing previous alignments through a convolutional layer). <a href="https://www.codecogs.com/eqnedit.php?latex=v{_{a}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?v{_{a}}" title="v{_{a}}" /></a>, W, U and F are weights to be learned.

The location-based attention doesn't care at all about the content of the input tokens but only care about their locations and the distances that exist between these tokens. With this limitation, one can expect it to be hard to correctly predict distances between consecutive phonemes and their corresponding input tokens without the decoder hidden states as source of information. One can take the example of a silence in the middle of the output sequence due to an "," token in the input sequence. A location-based attention might skip that silence or reduce it because it has no awareness of the content of previous decoder steps, but only keeps track of where it looked before and the text information.

#### [Hybrid attention](https://arxiv.org/pdf/1506.07503.pdf):

The hybrid attention as its name suggests, is a mix of the two previously discussed attention mechanisms. Like both of them, the only difference is in the computation of the energy:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;score(s_{i-1},&space;\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;score(s_{i-1},&space;\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j})" title="e_{ij} = score(s_{i-1}, \alpha_{i-1}, h_{j}) = v{_{a}}^{T}\ tanh(W s_{i-1} + V h_{j} + U f_{i, j})" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=s_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?s_{i-1}" title="s_{i-1}" /></a> are previous decoder RNN hidden states, <a href="https://www.codecogs.com/eqnedit.php?latex=\alpha_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\alpha_{i-1}" title="\alpha_{i-1}" /></a> are previous alignments and <a href="https://www.codecogs.com/eqnedit.php?latex=h_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{j}" title="h_{j}" /></a> is the j-th encoder hidden state. W, V, U and <a href="https://www.codecogs.com/eqnedit.php?latex=v{_{a}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?v{_{a}}" title="v{_{a}}" /></a> are the trainable parameters. Also <a href="https://www.codecogs.com/eqnedit.php?latex=f_{i,&space;j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{i,&space;j}" title="f_{i, j}" /></a> are the location features:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=f_{i}&space;=&space;F&space;\ast&space;\alpha_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{i}&space;=&space;F&space;\ast&space;\alpha_{i-1}" title="f_{i} = F \ast \alpha_{i-1}" /></a>
</p>

Usually, we keep all the Linear transformations in the score computation bias free, we can however add biases, which makes the attention computation:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;b_{1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;b_{2}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b_{3})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;b_{1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;b_{2}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b_{3})" title="e_{ij} = v{_{a}}^{T}\ tanh(W s_{i-1} + b_{1} + V h_{j} + b_{2} + U f_{i, j} + b_{3})" /></a>
</p>

Mathematically speaking, it is perfectly possible to combine the 3 bias terms in a single b vector, reducing the number of model parameters, and the model will learn to attribute values corresponding for the summed biases. The final energy computation becomes then:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b)" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i-1}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b)" title="e_{ij} = v{_{a}}^{T}\ tanh(W s_{i-1} + V h_{j} + U f_{i, j} + b)" /></a>
</p>

The hybrid attention takes in consideration both the content and the location of inputs tokens, hopefully getting best from both previous attentions and beating their limitations. Due to the better outcome of the Hybrid attention, we build the Tacotron-2 **"Location Sensitive Attention"** based on the Hybrid attention.

#### **Tacotron-2 Attention:**

Finally let's discuss the attention used in T2 which is the **"Location Sensitive Attention"**.
By reference to "We use the **location-sensitive attention** from [21], which extends the **additive attention** mechanism [22] to use **cumulative attention weights** from previous decoder time steps as an additional feature." which is extracted from the [Tacotron-2 paper](https://arxiv.org/pdf/1712.05884.pdf) we can assume that the context vector computation is similar to all previously seen attentions, and the only difference is in the computation of the energy. Here is our interpretation to the paper and which proved to give reasonable results since very early stages of training:

<p align="center">
<img src="https://image.ibb.co/iWUSn7/step_3400_align.png"/>
</p>

We compute our attention as follows:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=e_{ij}&space;=&space;score(s_{i},&space;c\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b)" target="_blank"><img src="https://latex.codecogs.com/gif.latex?e_{ij}&space;=&space;score(s_{i},&space;c\alpha_{i-1},&space;h_{j})&space;=&space;v{_{a}}^{T}\&space;tanh(W&space;s_{i}&space;&plus;&space;V&space;h_{j}&space;&plus;&space;U&space;f_{i,&space;j}&space;&plus;&space;b)" title="e_{ij} = score(s_{i}, c\alpha_{i-1}, h_{j}) = v{_{a}}^{T}\ tanh(W s_{i} + V h_{j} + U f_{i, j} + b)" /></a>
</p>

where we use <a href="https://www.codecogs.com/eqnedit.php?latex=s_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?s_{i}" title="s_{i}" /></a> which are the **current** decoding step RNN hidden state instead of previous one's (reason explained down below in the decoder section). We initialize the bias b to a vector of zeros, and expect the model to only change them if needed, else they will automatically converge to values close to 0. The location features are this time calculated using the cumulated alignments <a href="https://www.codecogs.com/eqnedit.php?latex=c\alpha_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c\alpha_{i-1}" title="c\alpha_{i-1}" /></a> as follows:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=f_{i}&space;=&space;F&space;\ast&space;c\alpha_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{i}&space;=&space;F&space;\ast&space;c\alpha_{i-1}" title="f_{i} = F \ast c\alpha_{i-1}" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=c\alpha_{i-1}&space;=&space;\sum_{j=1}^{i-1}\alpha_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c\alpha_{i-1}&space;=&space;\sum_{j=1}^{i-1}\alpha_{j}" title="c\alpha_{i-1} = \sum_{j=1}^{i-1}\alpha_{j}" /></a>
</p>

As illustrated mathematically, we supposed that cumulation of alignments is done additively. One might wonder why we chose to use an additive cumulation, why not a multiplicative one? At first, it was a choice due to pure intuition, but here is a diagram that shows that for a perfect alignment case, multiplicative cumulation is prone to loosing location information we're seeking:

<p align="center">
<img src="https://preview.ibb.co/mTUP0S/Tacotron_2_decoder.png"/>
</p>

With such cumulated previous alignments, we give the attention network an information about input characters it already attended to, which it can use to constantly keep moving forward in the sequence and avoid repeating undesirable voices.

So to wrap it up, to link the decoder outputs directly to the input tokens, we add few Linear / convolutional connections that the model uses to learn alignments. Alignments are then pushed against encoder inputs to determine the **context vector** which gives a good information about the most relevant token in the input sequence. Here's a simple diagram to wrap the process:

<p align="center">
<img src="https://preview.ibb.co/nRjhLS/cont.png"/>
</p>

## **Decoder:**

In this section, we cover the details of the Tacotron-2 decoder, explain how Attention, hidden states and outputs are computed at each decoding step. The actions at each decoding step can be summarized with the following chart:

<p align="center">
<img src="https://preview.ibb.co/i6dCn7/Tacotron_2_working_decoder.png"/>
</p>

A decoding step starts with feeding the previous output spectrogram frame (during synthesis) or the ground truth of the previous spectrogram frame (during training) to the Pre-Net layers. In the previous chart, **synthesis** specific actions are in **blue** while **training** specific actions are in **red**.

The outputs of the prenet are then concatenated to the context vector computed in the previous decoding step, and the whole is fed as input to the RNN decoder. This is usually called **"input feeding"**. We will come back on that in a moment.

The output of the decoder RNN are used as query vector for the computation of the new context vector (remember when we said that we use the current decoder hidden state for the computation of the context vector?). We will also explain this choice in a second.

Finally, the newly computed context vector is concatenated to the decoder outputs (hidden states) and fed to projections layers to predict the output (spectrogram frame) and the <stop_token> probability (which determines if the decoding should stop or not).

Most of the upcoming explanation is inspired by [this tensorflow tutorial](https://github.com/tensorflow/nmt/#background-on-the-attention-mechanism) which also exists on the Tensorflow official website.
As stated in the linked tutorial, there are many different attention variants. These variants depend on the form of the scoring function and the attention function, and on whether the previous state <a href="https://www.codecogs.com/eqnedit.php?latex=h_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{i-1}" title="h_{i-1}" /></a> is used instead of <a href="https://www.codecogs.com/eqnedit.php?latex=h_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?h_{i}" title="h_{i}" /></a> in the scoring function as originally suggested in (Bahdanau et al., 2015). Empirically, we found that only certain choices matter. First, the basic form of attention, i.e., **direct connections** between target (output) and source (input), needs to be present. Second, it's important to **feed the attention (context) vector to the next timestep** (input feeding) to **inform the network** about past attention decisions as demonstrated in (Luong et al., 2015). Lastly, choices of the **scoring function** can often result in **different performance**.

After having an in-depth look at [Tensorflow's attention_wrapper.py](https://github.com/tensorflow/tensorflow/blob/r1.7/tensorflow/contrib/seq2seq/python/ops/attention_wrapper.py) I chose to adopt a context vector computation "ala Luong" where the context vector is computed after the prediction of new hidden state <a href="https://www.codecogs.com/eqnedit.php?latex=s_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?s_{i}" title="s_{i}" /></a> but before generating the output <a href="https://www.codecogs.com/eqnedit.php?latex=y_{i}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{i}" title="y_{i}" /></a>. We also feed the previous context vector <a href="https://www.codecogs.com/eqnedit.php?latex=c_{i-1}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?c_{i-1}" title="c_{i-1}" /></a> to the decoder when computing the new hidden states to ensure the model knows which attention it attributed at the last decoding step. This is called the "input feeding" process.

Projection layers are common in decoders to project RNN hidden states to **output space**. As for the prenet, T2 paper authors mentioned that the prenet as **information bottleneck** was essential for learning attention. the "information bottleneck" term refers to the idea of transferring back the previous mel-spectrogram frame to a hidden representation level that can be interpreted by the decoder-RNN. Think about this as having two distinct representation spaces where one of them is the frequencies space used in the mel-spectrograms. The other is an abstract space that holds the network vision of these mel frames. The prenet holds the purpose of translating back the frames from frequency space to the hidden abstract space so that the RNN is able to predict the next frames. 

A side information to keep in mind: In our implementation, we support the use of a **reduction factor** that typically allows the decoder to predict **r** (reduction factor) Mel spectrogram frames in one decoding step. This proved to speed up computation and reduce memory usage. T2 paper states using r=1, we also experimented with higher reduction factors and we drew the following conclusions:
- Aside from speeding up computation (train/test times) and reducing memory usage, r=2 or r=3 allow for better alignments as they enable each decoding step to approximately model larger portions of a phoneme (75~100ms) allowing for more certain link between frames and text.
- Acoustic quality (voice clarity) however, when using Griffin-Lim, proved to work better with r=1. This is due to the fact that generated spectrograms with r=1 tend to have more high frequency details than those with higher reduction factors.
- For WaveNet purposes, as long as training is made in GTA mode, r=1, r=2 or r=3 makes no difference whatsoever on acoustic quality.
- Reduction factor does not necessarily impact prosody quality much, but we did notice that r=1 has a slightly less flat speech than with others.
- For final pretrained models we provide, we use r=1 to ensure that both our GL and WaveNet T2 models have a decent acoustic and prosody quality.

So, from a mathematical point of view, the i-th decoder step can be seen as the following series of equations:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=py_{i}&space;=&space;Prenet(y_{i-1})&space;=&space;Relu(W_{2}\&space;Relu(W_{1}y_{i-1}&space;&plus;&space;b_{1})&space;&plus;&space;b_{2})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?py_{i}&space;=&space;Prenet(y_{i-1})&space;=&space;Relu(W_{2}\&space;Relu(W_{1}y_{i-1}&space;&plus;&space;b_{1})&space;&plus;&space;b_{2})" title="py_{i} = Prenet(y_{i-1}) = Relu(W_{2}\ Relu(W_{1}y_{i-1} + b_{1}) + b_{2})" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=s_{i}&space;=&space;LSTM(LSTM(s_{i-1},&space;py_{i},&space;c_{i-1}))" target="_blank"><img src="https://latex.codecogs.com/gif.latex?s_{i}&space;=&space;LSTM(LSTM(s_{i-1},&space;py_{i},&space;c_{i-1}))" title="s_{i} = LSTM(LSTM(s_{i-1}, py_{i}, c_{i-1}))" /></a> (*)
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=y_{i}&space;=&space;Linear([s_{i};&space;c_{i}])&space;=&space;W_{p}&space;[s_{i};&space;c_{i}]&space;&plus;&space;b_{p}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{i}&space;=&space;Linear([s_{i};&space;c_{i}])&space;=&space;W_{p}&space;[s_{i};&space;c_{i}]&space;&plus;&space;b_{p}" title="y_{i} = Linear([s_{i}; c_{i}]) = W_{p} [s_{i}; c_{i}] + b_{p}" /></a>
</p>

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=y_{s,&space;i}&space;=&space;SigmLinear([s_{i};&space;c_{i}])&space;=&space;\sigma(W_{s}&space;[s_{i};&space;c_{i}]&space;&plus;&space;b_{s})" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{s,&space;i}&space;=&space;SigmLinear([s_{i};&space;c_{i}])&space;=&space;\sigma(W_{s}&space;[s_{i};&space;c_{i}]&space;&plus;&space;b_{s})" title="y_{s, i} = SigmLinear([s_{i}; c_{i}]) = \sigma(W_{s} [s_{i}; c_{i}] + b_{s})" /></a>
</p>

(*): Refer to Encoder section for LSTM outputs computation.

## **Post-Net:**

Last but not least, once the decoder is done decoding, the predicted Mel spectrogram is passed through a stack of convolutional layers with tanh non linearities to improve the overall output quality. This is probably due to the ability of convolutional layers to capture features in images or sequences especially that they see both past and future context in already decoded spectrograms. These convolutions are followed by a final linear projection layer to the output space.

Mathematically, the Post-Net output, called **"residual"**, can be computed with:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=y_{r}&space;=&space;PostNet(y)&space;=&space;W_{ps}&space;f_{ps}&space;&plus;&space;b_{ps}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{r}&space;=&space;PostNet(y)&space;=&space;W_{ps}&space;f_{ps}&space;&plus;&space;b_{ps}" title="y_{r} = PostNet(y) = W_{ps} f_{ps} + b_{ps}" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=f_{ps}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?f_{ps}" title="f_{ps}" /></a>, the post net convolutional features are computed as a stack of 5 convolutions with tanh activations:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=F_{ps,&space;i}&space;\ast&space;x" target="_blank"><img src="https://latex.codecogs.com/gif.latex?F_{ps,&space;i}&space;\ast&space;x" title="F_{ps, i} \ast x" /></a>
</p>

with x the output of previous convolutional layer or decoder output for the first Post-Net layer.

Finally, to get the **final features** of the **Spectrogram prediction network**, we sum the decoder spectrogram outputs with the residual to get the final outputs:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=y_{final}&space;=&space;y&space;&plus;&space;y_{r}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{final}&space;=&space;y&space;&plus;&space;y_{r}" title="y_{final} = y + y_{r}" /></a>
</p>

## **Post-Processor-Net:** (Optional)

Optionally, we add another post processing network used to predict linear scale spectrograms from their respective mel spectrograms.

This small network is simply a CBHG block like the ones used in [Tacotron-1](https://arxiv.org/pdf/1703.10135.pdf) followed by a linear projection layer.

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=y_{final\_lin}&space;=&space;W_{post\_proc}&space;CBHG(y_{final})&space;&plus;&space;b_{post\_proc}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?y_{final\_lin}&space;=&space;W_{post\_proc}&space;CBHG(y_{final})&space;&plus;&space;b_{post\_proc}" title="y_{final\_lin} = W_{post\_proc} CBHG(y_{final}) + b_{post\_proc}" /></a>
</p>

## **Training:**

In order to train the model, we use the summed mean squared error (MSE) from before and after the post-net to aid convergence. i.e: We minimize the following loss:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=\epsilon&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\epsilon&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}" title="\epsilon = \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{i})^{2} + \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{final, i})^{2}" /></a>
</p>

where n is the number of samples in the batch.

Optionally, if we choose to make linear spectrogram predictions, we define the linear loss base on the first norm:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=l1&space;=&space;\frac{1}{n}&space;\sum_{i=1}^{n}&space;\left&space;|&space;y_{real,&space;i}&space;-&space;y_{final\_lin,&space;i}&space;\right&space;|" target="_blank"><img src="https://latex.codecogs.com/gif.latex?l1&space;=&space;\frac{1}{n}&space;\sum_{i=1}^{n}&space;\left&space;|&space;y_{real,&space;i}&space;-&space;y_{final\_lin,&space;i}&space;\right&space;|" title="l1 = \frac{1}{n} \sum_{i=1}^{n} \left | y_{real, i} - y_{final\_lin, i} \right |" /></a>
</p>

We thus define our **linear loss** as:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=lin\_loss&space;=&space;\frac{1}{2}&space;l1&space;&plus;&space;\frac{1}{2}&space;l1_{low\_freq}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?lin\_loss&space;=&space;\frac{1}{2}&space;l1&space;&plus;&space;\frac{1}{2}&space;l1_{low\_freq}" title="lin\_loss = \frac{1}{2} l1 + \frac{1}{2} l1_{low\_freq}" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=l1_{low\_freq}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?l1_{low\_freq}" title="l1_{low\_freq}" /></a> is the same first norm but that only computes loss of low frequency components of the spectrogram. The **linear loss** **encourages **the model into optimizing ** low frequency** parts of the spectrogram prior to optimizing high frequency information reconstruction as low frequencies hold more speech information than high frequencies.

We also apply an L2 regularization with a weight of <a href="https://www.codecogs.com/eqnedit.php?latex=\lambda" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\lambda" title="\lambda" /></a> which makes the final loss function:

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex=loss&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}&space;&plus;&space;\lambda&space;\sum_{j=1}^{p}w_{j}^2" target="_blank"><img src="https://latex.codecogs.com/gif.latex?loss&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}&space;&plus;&space;\lambda&space;\sum_{j=1}^{p}w_{j}^2" title="loss = \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{i})^{2} + \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{final, i})^{2} + \lambda \sum_{j=1}^{p}w_{j}^2" /></a>
</p>

or optionally (when predicting linear spectrograms as well):

<p align="center">
<a href="https://www.codecogs.com/eqnedit.php?latex={\centering&space;loss&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}&space;&plus;&space;\frac{1}{2n}&space;\sum_{i=1}^{n}\left&space;|&space;y_{real,&space;i}&space;-&space;y_{final\_lin,&space;i}&space;\right&space;|&space;&plus;&space;\frac{1}{2n}&space;\sum_{i=1}^{n}\left&space;|&space;y_{real\_low,&space;i}&space;-&space;y_{final\_lin\_low,&space;i}&space;\right&space;|&space;&plus;&space;\lambda&space;\sum_{j=1}^{p}w_{j}^2}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?{\centering&space;loss&space;=&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{i})^{2}&space;&plus;&space;\frac{1}{n}\sum_{i=1}^{n}(y_{real,&space;i}&space;-&space;y_{final,&space;i})^{2}&space;&plus;&space;\frac{1}{2n}&space;\sum_{i=1}^{n}\left&space;|&space;y_{real,&space;i}&space;-&space;y_{final\_lin,&space;i}&space;\right&space;|&space;&plus;&space;\frac{1}{2n}&space;\sum_{i=1}^{n}\left&space;|&space;y_{real\_low,&space;i}&space;-&space;y_{final\_lin\_low,&space;i}&space;\right&space;|&space;&plus;&space;\lambda&space;\sum_{j=1}^{p}w_{j}^2}" title="{\centering loss = \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{i})^{2} + \frac{1}{n}\sum_{i=1}^{n}(y_{real, i} - y_{final, i})^{2} + \frac{1}{2n} \sum_{i=1}^{n}\left | y_{real, i} - y_{final\_lin, i} \right | + \frac{1}{2n} \sum_{i=1}^{n}\left | y_{real\_low, i} - y_{final\_lin\_low, i} \right | + \lambda \sum_{j=1}^{p}w_{j}^2}" /></a>
</p>

where <a href="https://www.codecogs.com/eqnedit.php?latex=\lambda" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\lambda" title="\lambda" /></a> is the regularization weight and p is the total number of weights in the network (filters are considered weights). Note that we don't regularize biases.

We minimize this loss using the [Adam optimizer](https://www.tensorflow.org/api_docs/python/tf/train/AdamOptimizer) to update the network parameters with the same training hyper-parameters described in our [hparams file](https://github.com/Rayhane-mamah/Tacotron-2/blob/master/hparams.py).


## **References and resources:**
- [Tensorflow Tutorial](https://github.com/tensorflow/nmt/#background-on-the-attention-mechanism)
- [Pytorch attention tutorial](https://github.com/spro/practical-pytorch/blob/master/seq2seq-translation/seq2seq-translation.ipynb)
- [Bahdanau et Al. (2015)](https://arxiv.org/pdf/1409.0473.pdf)
- [Luong et Al. (2015)](https://arxiv.org/pdf/1508.04025.pdf)
- [Sequence-to-Sequence Learning with Neural Networks](https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks.pdf)
- [Hybrid attention paper](https://arxiv.org/pdf/1506.07503.pdf)
- [Tacotron-2 revised paper](https://arxiv.org/pdf/1712.05884.pdf)

### Thank you for reading until the end. If you have any suggestions or questions, I am always at your disposal. Also feel free to check out the other wikis of this repository!