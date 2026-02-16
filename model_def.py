"""
Image Captioning Model Definition
Seq2Seq Architecture with ResNet50 Encoder and LSTM Decoder
MIRRORED FROM KAGGLE TRAINING NOTEBOOK - Literal class definitions for pickle compatibility
"""

import re
import torch
import torch.nn as nn
import torchvision.models as models
from torch.nn.utils.rnn import pack_padded_sequence
import numpy as np
from typing import List, Tuple, Dict, Union
import pickle


# =====================================================================
# VOCABULARY CLASS - Required for pickle.load compatibility
# =====================================================================

class Vocabulary:
    """
    Handles the mapping between words and their corresponding integer IDs.
    Essential for converting natural language captions into a format 
    the LSTM/GRU decoder can process.
    
    Dual support:
    - Uses stoi (string to index) and itos (index to string) internally
    - Provides idx2word and get_word() for inference compatibility
    """
    __module__ = "__main__"
    
    def __init__(self, freq_threshold):
        # 0: padding, 1: start of sentence, 2: end of sentence, 3: unknown words
        self.itos = {0: "<PAD>", 1: "<START>", 2: "<END>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
        # Alias for inference compatibility
        self.idx2word = self.itos
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)
    
    def get_word(self, idx: int) -> str:
        """Get word at index. Returns '<UNK>' if not found."""
        return self.itos.get(idx, "<UNK>")

    @staticmethod
    def tokenizer_eng(text):
        """Cleans text: lowercase, removes non-alphabetic chars, and splits into words."""
        return re.sub(r'[^a-zA-Z\s]', '', str(text)).lower().split()

    def build_vocabulary(self, sentence_list):
        """Filters words by frequency threshold to reduce noise in training."""
        from collections import Counter
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            for word in self.tokenizer_eng(sentence):
                frequencies[word] += 1

                # Add word to vocab only if it hits the frequency threshold
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        """Converts a string caption into a list of integers for the model."""
        tokenized_text = self.tokenizer_eng(text)
        return [
            self.stoi.get(token, self.stoi["<UNK>"])
            for token in tokenized_text
        ]

    def __call__(self, word: str) -> int:
        """Return index for a word (or UNK if not found)."""
        return self.stoi.get(word, self.stoi["<UNK>"])
    
    def __contains__(self, idx: int) -> bool:
        """Support 'in' operator for checking if token index exists in vocabulary."""
        return idx in self.itos
    
    def __getitem__(self, idx: int) -> str:
        """Support indexing: vocab[idx] returns the word at that token index."""
        return self.itos.get(idx, "<UNK>")


# =====================================================================
# ENCODER CNN - ResNet50 with proper backbone initialization
# =====================================================================

class EncoderCNN(nn.Module):
    """
    Encoder: ResNet50 backbone + projection layer.
    Grafts 14 trained Kaggle weights onto DEFAULT ResNet50 backbone.
    Processes raw images (batch, 3, 224, 224) → ResNet features (batch, 2048) → embedding (batch, embed_size).
    
    The forward pass includes explicit flattening to convert (batch, 2048, 1, 1) → (batch, 2048).
    This fixes matrix multiplication errors and ensures correct tensor dimensions.
    """
    
    def __init__(self, embed_size: int = 256):
        """
        Args:
            embed_size (int): Dimension of the projected features (default: 256)
        """
        super(EncoderCNN, self).__init__()
        # Load pre-trained ResNet50 with DEFAULT weights (265 layers)
        # These will be kept as-is unless checkpoint overrides them
        resnet = models.resnet50(weights='DEFAULT')
        # Remove the final classification layer (1000-class logits)
        # Keeps feature extraction backbone: 265 layers
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        # Project ResNet features (2048) to embedding dimension
        self.linear = nn.Linear(2048, embed_size)
        # BatchNorm stabilizes training
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)
        # ReLU activation
        self.relu = nn.ReLU()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images (torch.Tensor): Raw images (batch_size, 3, 224, 224)
        
        Returns:
            torch.Tensor: Projected features (batch_size, embed_size)
        """
        # Pass through ResNet50 backbone
        features = self.resnet(images)  # (batch, 2048, 1, 1)
        # CRITICAL FIX: Flatten to (batch, 2048) - handles "mat1 (672x224) vs mat2 (2048x256)" error
        features = features.view(features.size(0), -1)
        # Project to embedding dimension and apply normalization
        features = self.linear(features)     # (batch, embed_size)
        features = self.bn(features)        # Batch normalization
        return self.relu(features)          # ReLU activation


class DecoderRNN(nn.Module):
    """
    LSTM-based Decoder that generates captions from visual features.
    
    - Input: Visual features (batch_size, embed_size) + word embeddings (batch_size, seq_len, embed_size)
    - Output: Predictions (batch_size, seq_len, vocab_size)
    - Process: LSTM with embedding layer → vocabulary logits
    """
    
    def __init__(self, embed_size: int = 256, hidden_size: int = 512, 
                 vocab_size: int = 7689, num_layers: int = 1):
        """
        Args:
            embed_size (int): Dimension of word embeddings (default: 256)
            hidden_size (int): Dimension of LSTM hidden state (default: 512)
            vocab_size (int): Size of vocabulary (default: 7689)
            num_layers (int): Number of LSTM layers (default: 1)
        """
        super(DecoderRNN, self).__init__()
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        
        # Word embedding layer
        self.embed = nn.Embedding(vocab_size, embed_size)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output layer: hidden_size → vocab_size
        self.linear = nn.Linear(hidden_size, vocab_size)
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize embedding and output layer weights."""
        self.embed.weight.data.uniform_(-0.1, 0.1)
        self.linear.weight.data.uniform_(-0.1, 0.1)
        self.linear.bias.data.fill_(0)
    
    def forward(self, features: torch.Tensor, captions: torch.Tensor, 
                lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features (torch.Tensor): Encoded image features (batch_size, embed_size)
            captions (torch.Tensor): Tokenized captions (batch_size, seq_len)
            lengths (torch.Tensor): Actual lengths of captions (batch_size,)
        
        Returns:
            torch.Tensor: Logits of shape (total_tokens, vocab_size)
        """
        # Embed captions
        embeddings = self.embed(captions)  # (batch_size, seq_len, embed_size)
        
        # Concatenate image features with embeddings (initialize hidden state)
        embeddings = torch.cat((features.unsqueeze(1), embeddings), 1)  # (batch_size, seq_len+1, embed_size)
        
        # Pack padded sequences for efficient LSTM computation
        packed = pack_padded_sequence(embeddings, (lengths + 1).cpu(), 
                                     batch_first=True, enforce_sorted=False)
        
        # LSTM forward
        hiddens, _ = self.lstm(packed)
        
        # Unpack sequences
        hiddens, _ = nn.utils.rnn.pad_packed_sequence(hiddens, batch_first=True)
        
        # Project to vocabulary
        outputs = self.linear(hiddens)  # (batch_size, seq_len+1, vocab_size)
        
        return outputs


# =====================================================================
# CNN TO RNN MODEL - Complete Seq2Seq wrapper
# =====================================================================

class CNNtoRNN(nn.Module):
    """
    Complete Seq2Seq Image Captioning Model combining Encoder and Decoder.
    CRITICAL: Uses self.encoderCNN and self.decoderRNN (not self.encoder/self.decoder)
    """
    
    def __init__(self, embed_size: int = 256, hidden_size: int = 512, 
                 vocab_size: int = 7689, num_layers: int = 1):
        """
        Args:
            embed_size (int): Dimension of embeddings
            hidden_size (int): LSTM hidden dimension
            vocab_size (int): Vocabulary size
            num_layers (int): Number of LSTM layers
        """
        super(CNNtoRNN, self).__init__()
        self.encoderCNN = EncoderCNN(embed_size)
        self.decoderRNN = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)
    
    def forward(self, images: torch.Tensor, captions: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images (torch.Tensor): Image batch (batch_size, 3, 224, 224)
            captions (torch.Tensor): Caption tokens (batch_size, seq_len)
            lengths (torch.Tensor): Caption lengths (batch_size,)
        
        Returns:
            torch.Tensor: Logits (batch_size, seq_len+1, vocab_size)
        """
        features = self.encoderCNN(images)
        outputs = self.decoderRNN(features, captions, lengths)
        return outputs


# BACKWARD COMPATIBILITY ALIAS
ImageCaptioningModel = CNNtoRNN


class ImageCaptioningModel(nn.Module):
    """
    Complete Seq2Seq Image Captioning Model combining Encoder and Decoder.
    """
    
    def __init__(self, embed_size: int = 256, hidden_size: int = 512, 
                 vocab_size: int = 7689, num_layers: int = 1):
        """
        Args:
            embed_size (int): Dimension of embeddings
            hidden_size (int): LSTM hidden dimension
            vocab_size (int): Vocabulary size
            num_layers (int): Number of LSTM layers
        """
        super(ImageCaptioningModel, self).__init__()
        self.encoderCNN = EncoderCNN(embed_size)
        self.decoderRNN = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)
    
    def forward(self, images: torch.Tensor, captions: torch.Tensor, 
                lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images (torch.Tensor): Image batch (batch_size, 3, 224, 224)
            captions (torch.Tensor): Caption tokens (batch_size, seq_len)
            lengths (torch.Tensor): Caption lengths (batch_size,)
        
        Returns:
            torch.Tensor: Logits (total_tokens, vocab_size)
        """
        features = self.encoderCNN(images)
        outputs = self.decoderRNN(features, captions, lengths)
        return outputs



class BeamSearchDecoder:
    """
    Beam Search decoder for generating diverse captions.
    Explores multiple hypotheses at each step, keeping only top-k most probable ones.
    """
    
    def __init__(self, model: 'ImageCaptioningModel', vocab: Union[Dict, 'Vocabulary'],
                 beam_size: int = 3, max_length: int = 20, device: str = 'cpu'):
        """
        Args:
            model: The trained model
            vocab: Vocabulary instance with stoi and itos attributes
            beam_size (int): Number of beams to maintain (default: 3)
            max_length (int): Maximum caption length (default: 20)
            device (str): 'cpu' or 'cuda'
        """
        self.model = model
        self.vocab = vocab
        self.beam_size = beam_size
        self.max_length = max_length
        self.device = device
        
        # Extract special token indices from vocab
        self.start_idx = vocab.stoi.get("<START>", 1)
        self.end_idx = vocab.stoi.get("<END>", 2)
        self.pad_idx = vocab.stoi.get("<PAD>", 0)
    
    def generate(self, image_features: torch.Tensor) -> str:
        """
        Generate caption using beam search.
        
        Args:
            image_features (torch.Tensor): Encoded image features (1, embed_size)
        
        Returns:
            str: Generated caption
        """
        self.model.eval()
        
        with torch.no_grad():
            batch_size = image_features.shape[0]
            
            # Initialize beam: (log_prob, sequence)
            sequences = [[self.start_idx] for _ in range(self.beam_size)]
            log_probs = [0.0] * self.beam_size
            states = [None] * self.beam_size
            
            for t in range(self.max_length):
                all_candidates = []
                
                for i, (seq, log_p, state) in enumerate(zip(sequences, log_probs, states)):
                    if seq[-1] == self.end_idx:
                        all_candidates.append((log_p, seq, state))
                        continue
                    
                    # Get last token
                    last_token = torch.tensor([seq[-1]], device=self.device).unsqueeze(0)
                    
                    # Embed token: [1] → [1, embed_size]
                    embeds = self.model.decoderRNN.embed(last_token)
                    
                    # Ensure 3D input for LSTM: [1, embed_size] → [1, 1, embed_size]
                    if embeds.ndimension() == 2:
                        embeds = embeds.unsqueeze(1)
                    
                    # LSTM forward pass
                    if state is None:
                        lstm_out, (h, c) = self.model.decoderRNN.lstm(embeds)
                    else:
                        lstm_out, (h, c) = self.model.decoderRNN.lstm(embeds, state)
                    
                    # Get logits
                    logits = self.model.decoderRNN.linear(lstm_out.squeeze(1))
                    log_probs_step = torch.log_softmax(logits, dim=-1)
                    
                    # Get top beam_size predictions
                    top_log_probs, top_indices = torch.topk(log_probs_step, self.beam_size)
                    
                    for j in range(self.beam_size):
                        token = top_indices[0, j].item()
                        new_log_p = log_p + top_log_probs[0, j].item()
                        new_seq = seq + [token]
                        new_state = (h, c)
                        all_candidates.append((new_log_p, new_seq, new_state))
                
                # Select top beam_size candidates
                all_candidates.sort(key=lambda x: x[0], reverse=True)
                sequences = [x[1] for x in all_candidates[:self.beam_size]]
                log_probs = [x[0] for x in all_candidates[:self.beam_size]]
                states = [x[2] for x in all_candidates[:self.beam_size]]
                
                # Check if all beams are finished
                if all(seq[-1] == self.end_idx for seq in sequences):
                    break
            
            # Select best sequence
            best_seq = sequences[0]
        
        # Convert token indices to words using vocab.itos
        caption_words = []
        for idx in best_seq:
            if idx == self.end_idx:
                break
            if idx != self.start_idx and idx in self.vocab.itos:
                caption_words.append(self.vocab.itos[idx])
        
        caption = ' '.join(caption_words)
        return caption if caption else "No caption generated"


def greedy_search(model: 'ImageCaptioningModel', image_features: torch.Tensor,
                  vocab: Union[Dict, 'Vocabulary'], start_idx: int = 1, end_idx: int = 2,
                  max_length: int = 20) -> str:
    """
    Greedy decoding: select highest probability token at each step.
    Faster but may produce less diverse captions compared to beam search.
    
    Args:
        model: Trained model
        image_features (torch.Tensor): Encoded features (1, embed_size)
        vocab: Vocabulary instance with stoi and itos attributes
        start_idx (int): Start token index
        end_idx (int): End token index
        max_length (int): Maximum caption length
    
    Returns:
        str: Generated caption
    """
    model.eval()
    
    with torch.no_grad():
        sequence = [start_idx]
        state = None
        
        for _ in range(max_length):
            # Get embedding for last token: [1] → [1, embed_size]
            last_token = torch.tensor([sequence[-1]], device=image_features.device).unsqueeze(0)
            embeds = model.decoderRNN.embed(last_token)
            
            # Ensure 3D input for LSTM: [1, embed_size] → [1, 1, embed_size]
            if embeds.ndimension() == 2:
                embeds = embeds.unsqueeze(1)
            
            # LSTM forward
            if state is None:
                lstm_out, (h, c) = model.decoderRNN.lstm(embeds)
            else:
                lstm_out, (h, c) = model.decoderRNN.lstm(embeds, state)
            
            # Get prediction
            logits = model.decoderRNN.linear(lstm_out.squeeze(1))
            next_token = torch.argmax(logits, dim=-1).item()
            
            sequence.append(next_token)
            state = (h, c)
            
            if next_token == end_idx:
                break
    
    # Convert to words using vocab.itos
    caption_words = []
    for idx in sequence:
        if idx == end_idx:
            break
        if idx != start_idx and idx in vocab.itos:
            caption_words.append(vocab.itos[idx])
    
    return ' '.join(caption_words) if caption_words else "No caption generated"
