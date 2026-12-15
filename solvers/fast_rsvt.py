import numpy as np
from sklearn.utils.extmath import randomized_svd

class Fast_RSVT:
    def __init__(self, X, n_epochs=1000, n_iterations=5, required_rank=5, tol=1e-7, verbose=True, random_state=None, lambda_=None, mu=None, mu_bar=None, rho=None):
        self.X = X
        self.n_epochs = n_epochs
        self.n_iterations = n_iterations
        self.required_rank = required_rank
        self.verbose = verbose
        self.random_state = random_state
        self.tol = tol 
        self.lambda_ = lambda_
        self.rho = rho
        self.mu = mu
        self.mu_bar = mu_bar
        self.history = []
        
    @staticmethod
    def frobenius_norm(M):
        return np.linalg.norm(M, ord='fro')

    @staticmethod
    def shrink(M, tau):
        return np.sign(M) * np.maximum(np.abs(M) - tau, 0)

    def random_svt(self, M, tau, required_rank, n_iterations, random_state=None):
        m, n = M.shape
        max_rank = min(m, n)
        current_rank = min(required_rank, max_rank)
        step = max(1, int(0.05 * n))
        
        U, S, Vt = randomized_svd(M, n_components=current_rank, n_iter=n_iterations, random_state=random_state)
        rank = int((S > tau).sum())

        U = U[:, :rank]
        S = S[:rank] - tau
        Vt = Vt[:rank]

        L = (U * S) @ Vt

        if rank < current_rank:
            next_k = min(rank + 1, max_rank)

        else:
            next_k = min(rank + step, max_rank)

        return L, rank, next_k
    
    def fit(self):

        t, h, w = self.X.shape # [frame, height, width]
        M = self.X.reshape(t, h * w).T # [height*width, frame]
        m, n = M.shape
        
        if self.lambda_ is not None:
            lambda_ = self.lambda_
        else:
            lambda_ = 1 / np.sqrt(max(M.shape)) 

        if self.mu is not None:
            mu = self.mu
        else:
            mu = 1.25 / np.linalg.norm(M, 2)

        if self.mu_bar is not None:
            mu_bar = self.mu_bar
        else:
            mu_bar = mu * 1e7

        if self.rho is not None:
            rho = self.rho
        else:
            rho = 1.5
    
        S = np.zeros_like(M)
        Y = np.zeros_like(M)
        current_rank = self.required_rank
        self.history = []
    
        for epoch in range(self.n_epochs):
            # Update L
            L, rank, current_rank = self.random_svt(M - S + Y/mu, 1.0/mu, required_rank=current_rank, n_iterations=self.n_iterations, random_state=self.random_state)
    
            # Update S
            S = self.shrink(M - L + Y/mu, lambda_/mu)
    
            # Update Y
            Y = Y + mu * (M - L - S)
    
            # Update mu
            mu = min(mu * rho, mu_bar)
    
            # Check convergence
            error = self.frobenius_norm(M - L - S) / self.frobenius_norm(M)

            # Store history
            self.history.append(
                {"epoch": epoch, "error": error, "rank": rank, "current_rank": current_rank, "mu": mu}
            )

            if self.verbose and (epoch % 10 == 0 or error < self.tol or epoch == self.n_epochs - 1):
                print(f"Epoch {epoch+1} => Error: {error:.2e} | Rank: {rank} | mu: {mu:.4f}")

            if error < self.tol:
                break

        return L, S, rank