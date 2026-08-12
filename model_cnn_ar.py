# model_cnn_ar.py
"""LEGACY (frozen reference). Do not edit.

This is the original monolithic ProteinTrajectoryVAE preserved verbatim so
that historical checkpoints (e.g. outputs/best.ckpt) and prior runs remain
exactly reproducible. New work should use the modular system in
`var_model/` (model_type "v1_cnn_vae" rebuilds this class bit-for-bit
under the same seed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl



class Voxelizer2DScatter(nn.Module):
    """
    Differentiable 2D Gaussian "splat" rasterizer for a small number of points.
    Creates a (B,1,D,D) density map by scattering a small Gaussian kernel around each point.
    """
    def __init__(self, grid_size=128, sigma_px=1.5, kernel_size=7, jitter=0.0):
        super().__init__()
        assert kernel_size % 2 == 1
        self.D = int(grid_size)
        self.sigma_px = float(sigma_px)
        self.kernel_size = int(kernel_size)
        self.jitter = float(jitter)

        r = self.kernel_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(-r, r + 1),
            torch.arange(-r, r + 1),
            indexing="ij"
        )
        d2 = (xx.float() ** 2 + yy.float() ** 2)
        k = torch.exp(-0.5 * d2 / max(self.sigma_px ** 2, 1e-9))
        k = k / (k.sum() + 1e-12)
        self.register_buffer("kernel", k)

        offsets = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (K,2) = (dy,dx)
        self.register_buffer("offsets", offsets.long())

    def world_to_pixel(self, pts_xy, box_min, box_max):
        # pts_xy: (B,N,2) in world coords
        mn = box_min.view(1, 1, 2)
        mx = box_max.view(1, 1, 2)
        scale = (self.D - 1) / (mx - mn + 1e-12)
        return (pts_xy - mn) * scale

    def forward(self, pts_xy, box_min, box_max):
        """
        pts_xy: (B,N,2) in world coords
        returns: (B,1,D,D) density
        """
        if self.jitter > 0 and self.training:
            pts_xy = pts_xy + torch.randn_like(pts_xy) * self.jitter

        B, N, _ = pts_xy.shape
        D = self.D
        device = pts_xy.device

        uv = self.world_to_pixel(pts_xy, box_min, box_max)  # (B,N,2)
        ui = torch.round(uv[..., 0]).long()
        vi = torch.round(uv[..., 1]).long()

        offs = self.offsets.to(device)               # (K,2)
        w = self.kernel.reshape(-1).to(device)       # (K,)

        dens = torch.zeros((B, 1, D, D), device=device, dtype=torch.float32)

        # scatter kernel for each point
        for p in range(N):
            cx = ui[:, p]  # (B,)
            cy = vi[:, p]  # (B,)

            px = cx[:, None] + offs[None, :, 1]  # (B,K)
            py = cy[:, None] + offs[None, :, 0]  # (B,K)

            mask = (px >= 0) & (px < D) & (py >= 0) & (py < D)
            idx = (py * D + px).clamp(0, D * D - 1)               # (B,K)
            val = (w[None, :].expand(B, -1) * mask.float())       # (B,K)

            dens_view = dens[:, 0].view(B, -1)
            dens_view.scatter_add_(dim=1, index=idx, src=val)

        return torch.tanh(dens)


class FrameEncoder2D(nn.Module):
    """Rasterize points -> small CNN -> frame feature."""
    def __init__(self, frame_feat_dim=64, grid_size=128, sigma_px=1.5, kernel_size=7, jitter=0.0):
        super().__init__()
        self.vox = Voxelizer2DScatter(grid_size=grid_size, sigma_px=sigma_px, kernel_size=kernel_size, jitter=jitter)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        d = grid_size // 8
        self.proj = nn.Sequential(
            nn.Linear(64 * d * d, 128), nn.ReLU(inplace=True),
            nn.Linear(128, frame_feat_dim), nn.ReLU(inplace=True),
        )

    def forward(self, pts_b72, box_min, box_max):
        vox = self.vox(pts_b72, box_min, box_max)  # (B,1,D,D)
        feat = self.cnn(vox)
        return self.proj(torch.flatten(feat, 1))


class ProteinTrajectoryVAE(pl.LightningModule):
    """
    XY-only model.
    Predicts absolute positions using residual updates,
    but trains reconstruction on Δxy via Huber loss.
    """
    def __init__(
        self,
        num_proteins=7,
        point_dim=2,
        frame_feat_dim=64,
        enc_hidden_dim=64,
        latent_dim=32, #32 
        dec_hidden_dim=64,
        future_len=1,

        learning_rate=3e-4, #1e-4
        thermal_noise =0.1,

        # weights (ramped in train.py)
        beta=0.02, #0.05, #VAE KL regularization
        lambda_pos = 0.3,
        lambda_delta = 0.5,
        lambda_repulse = 1.0,
        lambda_drift= 0.1,

        gamma=0.0,
        lambda_vel=0.2,   
        lambda_motion=0.2,  

        box_min=(-1720.0, -1720.0),
        box_max=( 1720.0,  1720.0), 
        distance=300, #distance bt 2 proteins 
        

        teacher_forcing_start = 0.6,
        teacher_forcing_end   = 0.0,
        teacher_forcing_epochs = 60,

        # encoder raster
        grid_size=128,
        sigma_px=1.5,
        kernel_size=7,
        jitter=0.0,

        # reconstruction on Δxy
        huber_beta=5.0,
        delta_clip=10, #120.0,  #limits how far the model is allowed to move in one time step.
 
        struct_beta=0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.N = int(num_proteins)
        self.D = int(point_dim)
        assert self.D == 2, "This model is XY-only (point_dim must be 2)."
        self.future_len = int(future_len)
        self.learning_rate = float(learning_rate)
        self.thermal_noise = float(thermal_noise)


        # loss weights
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.lambda_vel = float(lambda_vel)
        self.lambda_repulse = float(lambda_repulse)
        self.lambda_pos = float(lambda_pos)
        self.lambda_delta = float(lambda_delta)
        self.lambda_motion = float(lambda_motion)
        self.lambda_drift = float(lambda_drift)
        self.d_min = float(distance)

    

         # box buffers (so they move to GPU automatically)
        self.register_buffer("box_min", torch.tensor(box_min, dtype=torch.float32))  # (2,)
        self.register_buffer("box_max", torch.tensor(box_max, dtype=torch.float32))  # (2,)

        # collision targets
        self.distance = float(distance)
        
        # teacher forcing
        self.tf_start = float(teacher_forcing_start)
        self.tf_end = float(teacher_forcing_end)
        self.tf_epochs = int(max(1, teacher_forcing_epochs))

        # recon stability
        self.huber_beta = float(huber_beta)
        self.delta_clip = float(delta_clip)
        self.struct_beta = float(struct_beta)

        # modules
        self.frame_encoder = FrameEncoder2D(
            frame_feat_dim=frame_feat_dim,
            grid_size=grid_size,
            sigma_px=sigma_px,
            kernel_size=kernel_size,
            jitter=jitter,
        )
        self.lstm_enc = nn.LSTM(frame_feat_dim, enc_hidden_dim, num_layers=1, batch_first=True)
        self.to_mu = nn.Linear(enc_hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(enc_hidden_dim, latent_dim)

        self.z_to_h = nn.Linear(latent_dim, dec_hidden_dim)
        self.gru_dec = nn.GRU(input_size=self.N * self.D, hidden_size=dec_hidden_dim, num_layers=1, batch_first=True)
        self.out_delta = nn.Linear(dec_hidden_dim, self.N * self.D)
        self.dropout = nn.Dropout(0.1)


    # ------------------------ wrapping box  ------------------------
    #wrapping box


    def apply_pbc(self, x):
        lower = self.box_min.to(x.device)
        box = (self.box_max - self.box_min).to(x.device)
        return (x - lower) % box + lower

    
    def pbc_distance(self, x):
        """Correct distances under PBC — minimum image convention."""
        box_size = (self.box_max - self.box_min).to(x.device)
        diff = x[:, :, :, None, :] - x[:, :, None, :, :]
        diff = diff - box_size * torch.round(diff / box_size)
        return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-12)


    # PBC-corrected difference between two sets of positions
    def pbc_diff(self, a, b):
        box = (self.box_max - self.box_min).to(a.device)  
        d = a - b
        d = d - box * torch.round(d / box)
        return d
    
 
  
    # ------------------------ core ------------------------
    def _teacher_forcing_prob(self):
        if not self.trainer:
            return self.tf_end
        e = max(0, self.current_epoch)
        if e >= self.tf_epochs:
            return self.tf_end
        span = self.tf_start - self.tf_end
        return self.tf_start - span * (e / self.tf_epochs)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


    def encode(self, x_past):
        B, T, _, _ = x_past.shape
        # wrap input
        x_past = self.apply_pbc(x_past)
        x_flat = x_past.reshape(B * T, self.N, self.D)
        # add noise
        if self.training and self.thermal_noise > 0:
            x_flat = x_flat + torch.randn_like(x_flat) * self.thermal_noise
            x_flat = self.apply_pbc(x_flat)
        f = self.frame_encoder(x_flat, self.box_min, self.box_max)
        f = self.dropout(f).reshape(B, T, -1)
        _, (h, _) = self.lstm_enc(f)
        h = h[-1]
        return self.to_mu(h), self.to_logvar(h)
    


    def decode_ar(self, z, last_ctx, y_gt=None, teacher_forcing_prob=0.0):
        B = z.size(0)
        h = torch.tanh(self.z_to_h(z)).unsqueeze(0)

        # Start wrapped
        inp = self.apply_pbc(last_ctx).reshape(B, 1, -1)

        outs = []

        for t in range(self.future_len):
            out, h = self.gru_dec(inp, h)
            delta = self.out_delta(out)
            delta = torch.clamp(delta, -self.delta_clip, self.delta_clip)

            next_flat = inp + delta
            next_xy = self.apply_pbc(next_flat.view(B, 1, self.N, self.D))
            next_flat = next_xy.view(B, 1, -1)  # wrapped state feeds into next step for stability

            outs.append(next_xy)

            use_gt = (
                self.training and y_gt is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1, device=inp.device).item() < teacher_forcing_prob
            )

            if use_gt:
                inp = self.apply_pbc(y_gt[:, t:t+1]).reshape(B, 1, -1)
            else:
                inp = next_flat   # ← wrapped state feeds into next step for stability

        return torch.cat(outs, dim=1)


    def forward(self, x_past, y_gt=None, teacher_forcing_prob=0.0):
        mu, logvar = self.encode(x_past)
        z = self.reparameterize(mu, logvar)
        last_ctx = x_past[:, -1:, :, :]
        y_pred = self.decode_ar(z, last_ctx, y_gt=y_gt, teacher_forcing_prob=teacher_forcing_prob)
        return y_pred, mu, logvar


    # ------------------------ losses ------------------------
    #the model knows how much to move at each step
    def _delta_targets(self, x_last, seq): 
        prev = torch.cat([x_last, seq[:, :-1]], dim=1)
        return seq - prev
    
  
#Absolute position accuracy loss, 

    def rmse_gt_pred(self, y, y_pred, eps=1e-8):
        diff = self.pbc_diff(y_pred, y)
        mse = (diff ** 2).mean()
        return torch.sqrt(mse + eps)
    

    def repulse_loss(self, y_pred):
    
        B, H, N, _ = y_pred.shape
        box = self.box_max - self.box_min

        diff = y_pred[:, :, :, None, :] - y_pred[:, :, None, :, :]
        diff = diff - box * torch.round(diff / box)

        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-12)

        tri = torch.triu(torch.ones(N, N, device=y_pred.device), diagonal=1).view(1,1,N,N)
        barrier = torch.clamp(self.distance - dist, min=0.0)
        norm = tri.sum() * B * H + 1e-12
        return (barrier ** 2 * tri).sum() / norm

    # def repulse_loss(self, y_pred):
    #     """
    #     y_pred: (B, H, N, 2) in world coordinates (already PBC-wrapped by decode_ar)
    #     Returns: loss_scalar (tensor)
    #     Behavior: quadratic penalty on distances < self.d_min, PBC-corrected
    #     """
    #     # pairwise distances under minimum-image convention
    #     # result shape: (B, H, N, N)
    #     dist = self.pbc_distance(y_pred)  

    #     B, H, N, _ = y_pred.shape

    #     # upper-triangular mask (exclude i==j and double-counting)
    #     tri_mask = torch.triu(torch.ones(N, N, device=y_pred.device, dtype=torch.bool), diagonal=1)  # (N,N)

    #     # select pairwise distances (B,H,P) where P = N*(N-1)/2
    #     pairwise = dist[:, :, tri_mask].view(B, H, -1)   # (B, H, P)

    #     # # collapse penalty: only positive when dist < d_min
    #     barrier = torch.clamp(self.d_min - pairwise, min=0.0)  # (B,H,P)
    #     # quadratic penalty -> stronger gradient as we approach/violate threshold
    #     repulsion = (barrier ** 2).mean()  # scalar
        

    #     # extra useful metric: minimum distance in this batch (for logging)
    #     min_dist = pairwise.min()

    #     return repulsion, min_dist


    def com_drift_loss(self, x_last, y_pred):
        """Prevent collective drift of the whole system.
        """
        com_last = x_last.mean(dim=2)   # (B, 1, 2) #center of mass of the last real frame. 
        com_pred = y_pred.mean(dim=2)   # (B, H, 2) #center of mass of the predicted future frames.
        drift = self.pbc_diff(com_pred, com_last).pow(2).mean() #Measure how far they differ, corrected for PBC.
        return torch.sqrt(drift + 1e-8) #The distance the whole system moved. 

#odel predicted the correct step movement. 
    def delta_motion_loss(self, x_last, y_pred, y_true):
        """
        # Compare the predicted motion (delta) to the true motion at each step, corrected for PBC.
         helps ensure the model learns the correct dynamics, not just the correct final positions.
        x_last: (B,1,N,2)   last past frame
        y_pred: (B,H,N,2)   predicted future frames
        y_true: (B,H,N,2)   ground truth future frames
        """

        # ---- Ground truth deltas (computes the real motion from last frame to next frame.) ----

        prev_true = torch.cat([x_last, y_true[:, :-1]], dim=1)         # previous frame for each GT step
        delta_true = self.pbc_diff(y_true, prev_true)   # delta_true = y_true - prev_true  # (B,H,N,2)

        # ---- Predicted deltas (movement of model predicted.) ----
        prev_pred = torch.cat([x_last, y_pred[:, :-1]], dim=1)
       
        delta_pred = self.pbc_diff(y_pred, prev_pred)

        # ---- Smooth L1 (Huber) loss ----
        # 
        return F.huber_loss(delta_pred, delta_true, delta=self.huber_beta)
        


    def velocity_consistency_loss(self, x_past, y_pred):
        """
         predicted next velocity similar to last observed velocity.
         helps with smoothness and prevents unrealistic jumps at the start of the prediction.
        x_past: (B, T, N, 2)
        y_pred: (B, H, N, 2)
        """
        # velocity from last past frames
        if x_past.shape[1] >= 2:
            v_past = self.pbc_diff(x_past[:, -1:], x_past[:, -2:-1])  # (B,1,N,2)
        else:
            return torch.tensor(0.0, device=x_past.device)  # can't compute with 1 frame

        # velocity of first predicted step
        x_last = x_past[:, -1:]
        v_pred = self.pbc_diff(y_pred[:, :1], x_last)  # (B,1,N,2)

        # penalize direction/magnitude mismatch
        return F.huber_loss(v_pred, v_past, delta=self.huber_beta)
    
    def compute_losses(self, x, y, y_pred, mu, logvar):
        x_last = self.apply_pbc(x[:, -1:])   # wrap once
        y = self.apply_pbc(y)                 # wrap once

        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
        pos_rmse = self.rmse_gt_pred(y, y_pred)
        lrep = self.repulse_loss(y_pred)
        lmotion = self.delta_motion_loss(x_last, y_pred, y)
        ldrift = self.com_drift_loss(x_last, y_pred)
        lv= self.velocity_consistency_loss(x, y_pred)
        
        total = (
            self.lambda_pos * pos_rmse #absolute position accuracy
            + self.lambda_repulse * lrep #avoid overlap
            + self.beta * kl # VAE regularization
            + self.lambda_delta * lmotion #local motion correctness
            + self.lambda_drift * ldrift #global drift prevention
            + self.lambda_vel * lv #velocity consistency
        )
        return  total, lrep, pos_rmse, lmotion, kl, ldrift,  lv 

        
   
        # ------------------------ Lightning ------------------------
 
    def training_step(self, batch, _):
        x, y = batch
        tfp = self._teacher_forcing_prob()
        y_pred, mu, logvar = self(x, y_gt=y, teacher_forcing_prob=tfp)
        total, lrep, pos_rmse, lmotion, kl, ldrift, lv = self.compute_losses(x, y, y_pred, mu, logvar)

        self.log_dict({
            "train_loss": total,
            "train_rep": lrep,
            "train_pos_rmse": pos_rmse,
            "train_lmotion":    lmotion,
            "train_kl": kl,
            "train_ldrift": ldrift, 
       
            "train_vel": lv,    
            "tf_prob": torch.tensor(tfp, device=self.device),
        }, prog_bar=True, on_epoch=True, on_step=False, batch_size=x.size(0))

        return total


    def validation_step(self, batch, _):
        x, y = batch
        y_pred, mu, logvar = self(x, y_gt=None, teacher_forcing_prob=0.0)
        total, lrep, pos_rmse, lmotion, kl, ldrift, lv = self.compute_losses(x, y, y_pred, mu, logvar)

        self.log_dict({
            "val_loss":           total,
            "val_pos_rmse":       pos_rmse,
            "val_rep":            lrep,
            "val_lmotion":        lmotion,
            "val_ldrift":         ldrift,
            "val_kl":             kl,
           
            "val_lvel":           lv,
        }, prog_bar=True, on_epoch=True, on_step=False, batch_size=x.size(0))
        return total
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=0.0)
    
  

    
 
