import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import librosa
import os

# --- Model Architecture ---
class AudioEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(AudioEncoder, self).__init__()
        # Encoder based on checkpoint keys: conv1->bn1->conv2->bn2->conv3->bn3->conv4->bn4->fc
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, latent_dim)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # Expect x: [Batch, 1, Freq, Time] or [Batch, Freq, Time]
        if x.dim() == 3:
            x = x.unsqueeze(1)
            
        x = self.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        x = self.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        x = self.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        x = self.relu(self.bn4(self.conv4(x)))
        
        x = self.pool(x)
        x = x.view(x.shape[0], -1)
        x = self.fc(x)
        return x

# --- Helper Functions ---

def preprocess_audio(file_path, sample_rate=22050, chunk_duration=3, verbose=False):
    """
    Loads an audio file, splits it into chunks, and computes Log Mel spectrograms.
    Returns a tensor of shape (num_chunks, 128, 130) or None if fails.
    """
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=sample_rate)
        
        # Calculate chunk size in samples
        chunk_samples = chunk_duration * sr
        
        # Discard if too short
        if len(y) < chunk_samples:
            if verbose:
                print(f"File {file_path} too short.")
            return None
            
        # Split into chunks
        num_chunks = int(len(y) // chunk_samples)
        chunks = []
        
        for i in range(num_chunks):
            start = i * chunk_samples
            end = start + chunk_samples
            y_chunk = y[start:end]
            
            # Compute Mel Spectrogram
            melspec = librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
            logmelspec = librosa.power_to_db(melspec, ref=np.max)
            
            # Resize or Crop to 130
            if logmelspec.shape[1] < 130:
                pad_width = 130 - logmelspec.shape[1]
                logmelspec = np.pad(logmelspec, ((0, 0), (0, pad_width)), mode='constant')
            else:
                logmelspec = logmelspec[:, :130]
                
            chunks.append(logmelspec)
            
        if not chunks:
            return None
            
        # Convert to tensor
        tensor = np.array(chunks)
        tensor = torch.tensor(tensor, dtype=torch.float32)
        return tensor
        
    except Exception as e:
        if verbose:
            print(f"Error preprocessing {file_path}: {e}")
        return None

# Global Model Cache
_model = None
_device = None

def load_model():
    global _model, _device
    if _model is None:
        _device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        encoder = AudioEncoder(latent_dim=128)
        # Note: SimCLR wrapper not strictly needed if we just want embedding from encoder
        # BUT checkpoint likely has 'encoder.' prefix.
        
        checkpoint_path = os.path.join("weights", "model.pth")
        if not os.path.exists(checkpoint_path):
             # Fallback for dev environment if run from root and weights/ doesn't exist yet?
             # But we created it.
             raise FileNotFoundError(f"Weights not found at {checkpoint_path}")
             
        checkpoint = torch.load(checkpoint_path, map_location=_device)
        state_dict = checkpoint['model_state_dict']
        
        # Remove 'encoder.' prefix if loading directly into AudioEncoder
        # Checkpoint structure: 'encoder.conv1...', 'projector...'
        # We only want encoder weights.
        
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                encoder_state[k.replace('encoder.', '')] = v
                
        encoder.load_state_dict(encoder_state)
        encoder.to(_device)
        encoder.eval()
        _model = encoder
        
    return _model, _device

def get_embedding(audio_path):
    """
    Returns the embedding for the given audio file.
    If file has multiple chunks, returns the mean embedding.
    """
    model, device = load_model()
    
    tensor = preprocess_audio(audio_path, verbose=False)
    if tensor is None:
        return None
        
    tensor = tensor.to(device)
    
    with torch.no_grad():
        # tensor shape: [chunks, 128, 130]
        # model expects [batch, 1, 128, 130] or [batch, 128, 130] handled in forward
        embeddings = model(tensor) # [chunks, 128]
        
    # Aggregate (mean)
    mean_embedding = torch.mean(embeddings, dim=0).cpu().numpy()
    return mean_embedding

def predict_track(noisy_audio_path, database):
    """
    Predicts the track/genre for a noisy audio file given a database.
    database: dict with keys 'X' (numpy array of embeddings), 'y' (labels/genres), 'paths' (filenames)
    """
    embedding = get_embedding(noisy_audio_path)
    if embedding is None:
        return None
        
    # Normalize query
    query = embedding / (np.linalg.norm(embedding) + 1e-8)
    
    # Database
    X_db = database['X']
    y_db = database['y']
    
    # Normalize DB (assuming not already normalized, or re-normalizing is cheap)
    norms = np.linalg.norm(X_db, axis=1, keepdims=True)
    X_db_norm = X_db / (norms + 1e-8)
    
    # Similarity
    sims = np.dot(X_db_norm, query)
    best_idx = np.argmax(sims)
    
    return {
        'genre': y_db[best_idx],
        'score': float(sims[best_idx]),
        'embedding': embedding
    }
