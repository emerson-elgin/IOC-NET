import albumentations as A


class UnderwaterAugmentation:
    """Custom augmentations for underwater images."""
    
    @staticmethod
    def color_shift(limit=0.1, p=0.5):
        """Simulate underwater color shifts."""
        return A.RGBShift(r_shift_limit=int(limit*255), 
                         g_shift_limit=int(limit*255), 
                         b_shift_limit=int(limit*255), p=p)
    
    @staticmethod
    def water_particles(p=0.3):
        """Simulate water particles and suspended matter."""
        return A.Compose([
            A.GaussNoise(var_limit=(10, 50), p=p),
            A.ISONoise(p=p)
        ])
    
    @staticmethod
    def light_attenuation(p=0.3):
        """Simulate light attenuation effects."""
        return A.RandomBrightnessContrast(
            brightness_limit=(-0.2, 0.0),
            contrast_limit=(-0.2, 0.0),
            p=p
        )