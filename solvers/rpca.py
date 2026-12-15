import numpy as np

# Robust PCA using Alternating Direction Method of Multipliers (ADMM)
class RPCA:
    def __init__(self, X, n_epochs=1000, tol=1e-7, lambda_=None, mu=None, verbose=True):
        self.X = X
        self.n_epochs = n_epochs
        self.tol = tol
        self.lambda_ = lambda_
        self.mu = mu
        self.lambda_ = lambda_
        self.verbose = verbose
        self.history = []

    @staticmethod
    def frobenius_norm(M):
        return np.linalg.norm(M, ord='fro')

    @staticmethod
    def shrink(M, tau):
        return np.sign(M) * np.maximum(np.abs(M) - tau, 0)

    def svt(self, M, tau):
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        s_shrinked = self.shrink(S, tau)
        rank = int((s_shrinked > 0).sum())

        U = U[:, :rank]
        S_shrunk = s_shrinked[:rank]
        Vt = Vt[:rank]

        L = (U * S_shrunk) @ Vt

        return L, rank
    
    def fit(self):
        t, m, n = self.X.shape # [frame, height, width]
        
        M = self.X.reshape(t, m * n).T # [height*width, frame]

        if self.lambda_ is not None:
            lambda_ = self.lambda_
        else:
            lambda_ = 1 / np.sqrt(max(M.shape)) 
       
        if self.mu is not None:
            mu = self.mu
        else:
            # mu from Robust PCA? by Candes et al.
            mu = np.prod(M.shape) / (4 * np.linalg.norm(M.flatten(), ord=1))
            # mu = 1.25 / self.frobenius_norm(M)

        S = np.zeros_like(M)
        Y = np.zeros_like(M)

        self.history = []

        print(f"mu = {mu}")

        for epoch in range(self.n_epochs):
            # Update L
            L, rank = self.svt(M - S + Y/mu, 1.0/mu)

            # Update S
            S = self.shrink(M - L + Y/mu, lambda_/mu)

            # Update Y
            Y += mu * (M - L - S)

            # Check convergence
            error = self.frobenius_norm(M - L - S) / self.frobenius_norm(M)

            # Store history
            self.history.append(
                {"epoch": epoch, "error": error, "rank": rank, "mu": mu}
            )

            if self.verbose and (epoch % 10 == 0 or error < self.tol or epoch == self.n_epochs - 1):
                print(f"Epoch {epoch+1} => Error: {error:.2e} | Rank: {rank}")
            
            if error < self.tol:
                break
            
        return L, S, rank