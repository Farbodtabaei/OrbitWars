"""
JAX/Flax Dual-Head Strategic Agent Networks

This module defines the neural network architectures used for training.
For feature encoding and game logic, see jax_strategic_agent.py.
For action generation, see jax_policy.py.

Network Outputs:
1. Score - Which planet pair to attack (WHERE)
2. Ship Fraction - What % of ships to send (HOW MANY)

This allows the agent to:
- Hold reserves for defense
- Multi-pronged attacks with different strengths
- Adaptive strategy based on threat level

Available Networks:
- StrategicNetworkDualHead: Standard dual-head (4.6K params, fast training)
- StrategicNetworkDualHeadDeep: Deeper variant (20K params, longer training)

EXACT NumPy port of jax_network.py for Kaggle submission.
"""
import numpy as np


class StrategicNetworkDualHead:
    """Configurable dual-head network for tactical decision making

    Architecture:
    - N shared hidden layers (hidden_size units each)
    - 2 separate heads (hidden_size/2 units + output each)

    Examples:
    - depth=2, hidden=16: ~386 params (heuristic-driven, ultra-fast ES)
    - depth=2, hidden=64: ~4,674 params (balanced capacity)
    - depth=3, hidden=128: ~28,162 params (high capacity)

    Input: [batch, 20] feature vectors (see jax_strategic_agent.py for encoding)
    Output: (scores, ship_fractions)
        - scores: [batch] attack priority scores (unbounded)
        - ship_fractions: [batch] fraction of ships to send (0.1-0.95)
    """

    def __init__(self, params_dict, hidden_size=64, depth=2):
        """
        Initialize with trained parameters.

        Args:
            params_dict: Dictionary containing network weights
            hidden_size: Size of hidden layers (default: 64)
            depth: Number of shared layers (default: 2)
        """
        self.params = params_dict
        self.hidden_size = hidden_size
        self.depth = depth

    @staticmethod
    def leaky_relu(x, negative_slope=0.01):
        """Leaky ReLU activation (preserves negative temporal features)"""
        return np.where(x > 0, x, x * negative_slope)

    @staticmethod
    def sigmoid(x):
        """Sigmoid activation with numerical stability"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, pair_features):
        """
        Forward pass through the network.

        Args:
            pair_features: [batch, 20] input features

        Returns:
            scores: [batch] unbounded attack priority scores
            ship_fractions: [batch] fraction of ships to send (0.1-0.95)
        """
        x = pair_features

        # Shared feature extraction (configurable depth)
        # Using Leaky ReLU to preserve negative temporal features (enemy predictions)
        for i in range(self.depth):
            w = self.params['shared'][i]['kernel']
            b = self.params['shared'][i]['bias']
            x = np.dot(x, w) + b
            x = self.leaky_relu(x, negative_slope=0.01)

        # HEAD 1: Score (target prioritization)
        w_score_hidden = self.params['score_head']['hidden_kernel']
        b_score_hidden = self.params['score_head']['hidden_bias']
        score_head = np.dot(x, w_score_hidden) + b_score_hidden
        score_head = self.leaky_relu(score_head, negative_slope=0.01)

        w_score_out = self.params['score_head']['kernel']
        b_score_out = self.params['score_head']['bias']
        scores = np.dot(score_head, w_score_out) + b_score_out
        scores = scores.squeeze(-1) if scores.ndim > 1 else scores

        # HEAD 2: Ship fraction (resource allocation)
        w_frac_hidden = self.params['ship_head']['hidden_kernel']
        b_frac_hidden = self.params['ship_head']['hidden_bias']
        fraction_head = np.dot(x, w_frac_hidden) + b_frac_hidden
        fraction_head = self.leaky_relu(fraction_head, negative_slope=0.01)

        w_frac_out = self.params['ship_head']['kernel']
        b_frac_out = self.params['ship_head']['bias']
        ship_fractions = np.dot(fraction_head, w_frac_out) + b_frac_out
        ship_fractions = self.sigmoid(ship_fractions).squeeze(-1) if ship_fractions.ndim > 1 else self.sigmoid(ship_fractions)
        ship_fractions = np.clip(ship_fractions, 0.1, 0.95)

        return scores, ship_fractions

    def __call__(self, pair_features):
        """Make the class callable like Flax modules"""
        return self.forward(pair_features)


class StrategicNetworkDualHeadDeep:
    """Deeper dual-head network with increased capacity

    Architecture:
    - 3 shared hidden layers (128→128→64 units)
    - 2 deeper heads (64→32→output each)
    - Total: ~14,000 parameters (20 input features)
    - Recommended for: Extended training, 100+ generations

    Input: [batch, 20] feature vectors
    Output: (scores, ship_fractions)
        - scores: [batch] attack priority scores (unbounded)
        - ship_fractions: [batch] fraction of ships to send (0.1-0.95)
    """

    def __init__(self, params_dict, hidden_size=128):
        """
        Initialize with trained parameters.

        Args:
            params_dict: Dictionary containing network weights
            hidden_size: Size of hidden layers (default: 128)
        """
        self.params = params_dict
        self.hidden_size = hidden_size

    @staticmethod
    def leaky_relu(x, negative_slope=0.01):
        """Leaky ReLU activation (preserves negative temporal features)"""
        return np.where(x > 0, x, x * negative_slope)

    @staticmethod
    def sigmoid(x):
        """Sigmoid activation with numerical stability"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, pair_features):
        """
        Forward pass through the network.

        Args:
            pair_features: [batch, 20] input features

        Returns:
            scores: [batch] unbounded attack priority scores
            ship_fractions: [batch] fraction of ships to send (0.1-0.95)
        """
        x = pair_features

        # Deeper shared feature extraction
        # Using Leaky ReLU to preserve negative temporal features
        w0 = self.params['shared'][0]['kernel']
        b0 = self.params['shared'][0]['bias']
        x = np.dot(x, w0) + b0
        x = self.leaky_relu(x, negative_slope=0.01)

        w1 = self.params['shared'][1]['kernel']
        b1 = self.params['shared'][1]['bias']
        x = np.dot(x, w1) + b1
        x = self.leaky_relu(x, negative_slope=0.01)

        w2 = self.params['shared'][2]['kernel']
        b2 = self.params['shared'][2]['bias']
        x = np.dot(x, w2) + b2
        x = self.leaky_relu(x, negative_slope=0.01)

        # HEAD 1: Score (deeper prioritization)
        w_score_h1 = self.params['score_head']['hidden1_kernel']
        b_score_h1 = self.params['score_head']['hidden1_bias']
        score_head = np.dot(x, w_score_h1) + b_score_h1
        score_head = self.leaky_relu(score_head, negative_slope=0.01)

        w_score_h2 = self.params['score_head']['hidden2_kernel']
        b_score_h2 = self.params['score_head']['hidden2_bias']
        score_head = np.dot(score_head, w_score_h2) + b_score_h2
        score_head = self.leaky_relu(score_head, negative_slope=0.01)

        w_score_out = self.params['score_head']['kernel']
        b_score_out = self.params['score_head']['bias']
        scores = np.dot(score_head, w_score_out) + b_score_out
        scores = scores.squeeze(-1) if scores.ndim > 1 else scores

        # HEAD 2: Ship fraction (deeper allocation)
        w_frac_h1 = self.params['ship_head']['hidden1_kernel']
        b_frac_h1 = self.params['ship_head']['hidden1_bias']
        fraction_head = np.dot(x, w_frac_h1) + b_frac_h1
        fraction_head = self.leaky_relu(fraction_head, negative_slope=0.01)

        w_frac_h2 = self.params['ship_head']['hidden2_kernel']
        b_frac_h2 = self.params['ship_head']['hidden2_bias']
        fraction_head = np.dot(fraction_head, w_frac_h2) + b_frac_h2
        fraction_head = self.leaky_relu(fraction_head, negative_slope=0.01)

        w_frac_out = self.params['ship_head']['kernel']
        b_frac_out = self.params['ship_head']['bias']
        ship_fractions = np.dot(fraction_head, w_frac_out) + b_frac_out
        ship_fractions = self.sigmoid(ship_fractions).squeeze(-1) if ship_fractions.ndim > 1 else self.sigmoid(ship_fractions)
        ship_fractions = np.clip(ship_fractions, 0.1, 0.95)

        return scores, ship_fractions

    def __call__(self, pair_features):
        """Make the class callable like Flax modules"""
        return self.forward(pair_features)


def load_network_from_file(weight_path, network_type='standard', hidden_size=64, depth=1):
    """
    Load trained weights and create NumPy network.

    Args:
        weight_path: Path to .npy weights file
        network_type: 'standard' or 'deep'
        hidden_size: Size of hidden layers (64 for standard, 128 for deep)
        depth: Number of shared layers (2 for standard, 3 for deep)

    Returns:
        StrategicNetworkDualHead or StrategicNetworkDualHeadDeep instance
    """
    # Load flat parameters
    checkpoint = np.load(weight_path, allow_pickle=True)

    # Handle different checkpoint formats
    if isinstance(checkpoint, np.ndarray) and checkpoint.ndim > 0:
        # Direct flat array (1D numpy array)
        params_flat = checkpoint
    elif isinstance(checkpoint, np.ndarray) and checkpoint.ndim == 0:
        # 0-d numpy array containing a dict - extract it
        checkpoint = checkpoint.item()
        if isinstance(checkpoint, dict):
            if 'flat_params' in checkpoint:
                params_flat = checkpoint['flat_params']
            elif 'params' in checkpoint:
                raise ValueError("Checkpoint has 'params' dict - need flat_params for numpy submission")
            else:
                raise ValueError(f"Unknown checkpoint format with keys: {list(checkpoint.keys())}")
        else:
            raise ValueError(f"0-d array contains non-dict: {type(checkpoint)}")
    elif isinstance(checkpoint, dict):
        # Direct dict
        if 'flat_params' in checkpoint:
            params_flat = checkpoint['flat_params']
        elif 'params' in checkpoint:
            raise ValueError("Checkpoint has 'params' dict - need flat_params for numpy submission")
        else:
            raise ValueError(f"Unknown checkpoint format with keys: {list(checkpoint.keys())}")
    else:
        raise ValueError(f"Unknown checkpoint type: {type(checkpoint)}")

    if network_type == 'standard':
        # Unravel standard network (depth=2, hidden=64)
        # Architecture: 20→64→64 (shared), 64→32→1 (score), 64→32→1 (ship)
        # JAX ravel_pytree flattens in ALPHABETICAL order: bias before kernel!

        offset = 0
        params_dict = {'shared': [], 'score_head': {}, 'ship_head': {}}

        # Shared layers (depth layers)
        for i in range(depth):
            if i == 0:
                in_size = 20
            else:
                in_size = hidden_size
            out_size = hidden_size

            # bias first
            b = params_flat[offset:offset+out_size]
            offset += out_size

            # kernel second
            w_size = in_size * out_size
            w = params_flat[offset:offset+w_size].reshape(in_size, out_size)
            offset += w_size

            params_dict['shared'].append({'kernel': w, 'bias': b})

        # Score head layer 1 (hidden_size → hidden_size//2)
        head_hidden = hidden_size // 2
        b = params_flat[offset:offset+head_hidden]
        offset += head_hidden
        w_size = hidden_size * head_hidden
        w = params_flat[offset:offset+w_size].reshape(hidden_size, head_hidden)
        offset += w_size

        # Score head layer 2 (hidden_size//2 → 1)
        b_out = params_flat[offset:offset+1]
        offset += 1
        w_out = params_flat[offset:offset+head_hidden].reshape(head_hidden, 1)
        offset += head_hidden

        params_dict['score_head'] = {
            'hidden_kernel': w,
            'hidden_bias': b,
            'kernel': w_out,
            'bias': b_out
        }

        # Ship head layer 1 (hidden_size → hidden_size//2)
        b = params_flat[offset:offset+head_hidden]
        offset += head_hidden
        w_size = hidden_size * head_hidden
        w = params_flat[offset:offset+w_size].reshape(hidden_size, head_hidden)
        offset += w_size

        # Ship head layer 2 (hidden_size//2 → 1)
        b_out = params_flat[offset:offset+1]
        offset += 1
        w_out = params_flat[offset:offset+head_hidden].reshape(head_hidden, 1)
        offset += head_hidden

        params_dict['ship_head'] = {
            'hidden_kernel': w,
            'hidden_bias': b,
            'kernel': w_out,
            'bias': b_out
        }

        return StrategicNetworkDualHead(params_dict, hidden_size=hidden_size, depth=depth)

    elif network_type == 'deep':
        # Unravel deep network (3 shared: 128→128→64, 2-layer heads)
        offset = 0
        params_dict = {'shared': [], 'score_head': {}, 'ship_head': {}}

        # Shared layer 0: 20 → 128
        b = params_flat[offset:offset+128]
        offset += 128
        w = params_flat[offset:offset+20*128].reshape(20, 128)
        offset += 20*128
        params_dict['shared'].append({'kernel': w, 'bias': b})

        # Shared layer 1: 128 → 128
        b = params_flat[offset:offset+128]
        offset += 128
        w = params_flat[offset:offset+128*128].reshape(128, 128)
        offset += 128*128
        params_dict['shared'].append({'kernel': w, 'bias': b})

        # Shared layer 2: 128 → 64
        b = params_flat[offset:offset+64]
        offset += 64
        w = params_flat[offset:offset+128*64].reshape(128, 64)
        offset += 128*64
        params_dict['shared'].append({'kernel': w, 'bias': b})

        # Score head layer 1: 64 → 64
        b = params_flat[offset:offset+64]
        offset += 64
        w = params_flat[offset:offset+64*64].reshape(64, 64)
        offset += 64*64

        # Score head layer 2: 64 → 32
        b2 = params_flat[offset:offset+32]
        offset += 32
        w2 = params_flat[offset:offset+64*32].reshape(64, 32)
        offset += 64*32

        # Score head layer 3: 32 → 1
        b_out = params_flat[offset:offset+1]
        offset += 1
        w_out = params_flat[offset:offset+32].reshape(32, 1)
        offset += 32

        params_dict['score_head'] = {
            'hidden1_kernel': w,
            'hidden1_bias': b,
            'hidden2_kernel': w2,
            'hidden2_bias': b2,
            'kernel': w_out,
            'bias': b_out
        }

        # Ship head layer 1: 64 → 64
        b = params_flat[offset:offset+64]
        offset += 64
        w = params_flat[offset:offset+64*64].reshape(64, 64)
        offset += 64*64

        # Ship head layer 2: 64 → 32
        b2 = params_flat[offset:offset+32]
        offset += 32
        w2 = params_flat[offset:offset+64*32].reshape(64, 32)
        offset += 64*32

        # Ship head layer 3: 32 → 1
        b_out = params_flat[offset:offset+1]
        offset += 1
        w_out = params_flat[offset:offset+32].reshape(32, 1)
        offset += 32

        params_dict['ship_head'] = {
            'hidden1_kernel': w,
            'hidden1_bias': b,
            'hidden2_kernel': w2,
            'hidden2_bias': b2,
            'kernel': w_out,
            'bias': b_out
        }

        return StrategicNetworkDualHeadDeep(params_dict, hidden_size=hidden_size)

    else:
        raise ValueError(f"Unknown network_type: {network_type}")
