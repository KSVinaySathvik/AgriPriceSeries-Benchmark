import torch
from . import soft_dtw
from . import path_soft_dtw
from . import register_loss
@register_loss("dilate_loss")
def dilate_loss(outputs, targets, alpha:float = 0.5, gamma:float = 0.01):
	# outputs, targets: shape (batch_size, N_output, n_vars)
	device = outputs.device
	batch_size, N_output, n_vars = outputs.shape
	softdtw_batch = soft_dtw.SoftDTWBatch.apply
	path_dtw = path_soft_dtw.PathDTWBatch.apply
	Omega = soft_dtw.pairwise_distances(torch.arange(1,N_output+1, dtype=torch.float32).view(N_output,1)).to(device)

	loss_shape_total = 0.0
	loss_temporal_total = 0.0
	for v in range(n_vars):
		D = torch.zeros((batch_size, N_output, N_output)).to(device)
		for k in range(batch_size):
			Dk = soft_dtw.pairwise_distances(targets[k,:,v].reshape(-1,1), outputs[k,:,v].reshape(-1,1))
			D[k:k+1,:,:] = Dk
		loss_shape_total += softdtw_batch(D,gamma)
		path = path_dtw(D,gamma)
		loss_temporal_total += torch.sum(path*Omega) / (N_output*N_output)

	loss_shape = loss_shape_total / n_vars
	loss_temporal = loss_temporal_total / n_vars
	loss = alpha*loss_shape + (1-alpha)*loss_temporal
	return loss
