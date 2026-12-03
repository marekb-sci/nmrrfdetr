import numpy as np
import torch

class GaussianNoiseGenerator:
    def __init__(self, noise_min=0., noise_max=0.05, batch_mode=True):
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.batch_mode = batch_mode

    def __call__(self, image):
        if self.batch_mode:
            noise_intensity = np.random.uniform(self.noise_min, self.noise_max, size=(image.shape[0], *([1] * (image.ndim - 1))))
        else:
            noise_intensity = np.random.uniform(self.noise_min, self.noise_max)
        return image + np.random.randn(*image.shape) * noise_intensity

class BaselineNoiseGenerator:
    """Simulates baseline distortion using low-frequency sine waves or polynomials."""
    def __init__(self, intensity_min=0.0, intensity_max=0.1):
        self.intensity_min = intensity_min
        self.intensity_max = intensity_max
        
    def __call__(self, image):
        # image shape: (B, H, W)
        B, H, W = image.shape
        x = np.linspace(0, 1, W)
        y = np.linspace(0, 1, H)
        X, Y = np.meshgrid(x, y)
        
        for i in range(B):
            intensity = np.random.uniform(self.intensity_min, self.intensity_max)
            # Random low-frequency baseline
            freq_x = np.random.uniform(0.5, 2.0)
            freq_y = np.random.uniform(0.5, 2.0)
            phase_x = np.random.uniform(0, 2*np.pi)
            phase_y = np.random.uniform(0, 2*np.pi)
            
            baseline = np.sin(2 * np.pi * freq_x * X + phase_x) * np.cos(2 * np.pi * freq_y * Y + phase_y)
            image[i] += intensity * baseline
            
        return image

class CombinedNoiseGenerator:
    def __init__(self, generators):
        self.generators = generators
        
    def __call__(self, image):
        for gen in self.generators:
            image = gen(image)
        return image

class AdditivePeaksNoiseGenerator:
    """Wrapper around DataGenerator to generate small additive peaks as noise."""
    def __init__(self, data_generator):
        self.data_generator = data_generator
        
    def __call__(self, image):
        batch_size = image.shape[0]
        noise_image, _, _ = self.data_generator.generate_batch(batch_size=batch_size, tensorize=False)
        return image + noise_image
