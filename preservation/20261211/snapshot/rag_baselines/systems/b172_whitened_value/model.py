"""CPU-only readout of existing same-pass states; no encoder or model call."""
import numpy as np

class WhitenedValue:
    def __init__(self,pca,dimensions,hidden_dimensions,scale,classifier):
        self.pca=pca;self.dimensions=dimensions;self.hidden_dimensions=hidden_dimensions;self.scale=scale;self.classifier=classifier
    def transform(self,x):
        h=x[:,:self.hidden_dimensions];d=self.dimensions
        z=(h-self.pca.mean_)@self.pca.components_[:d].T
        z=z/np.sqrt(np.maximum(self.pca.explained_variance_[:d],1e-8))
        return np.concatenate([z,x[:,self.hidden_dimensions:]],axis=1)
    def predict_proba(self,x):return self.classifier.predict_proba(self.scale.transform(self.transform(x)))
