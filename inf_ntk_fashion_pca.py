import torch
import torch.nn as nn
import torch.optim as optim
import gpytorch
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.interpolate import griddata
from scipy.interpolate import Rbf
from ntk_1 import NTK
from ntk_numpy import NTK as NTK_NUMPY
from nngp import NNGP
from nngp_numpy import NNGP as NNGP_NUMPY
from torch_kmeans import KMeans
from dppy.finite_dpps import FiniteDPP
from adabelief_pytorch import AdaBelief
from inf_ntk import InfNTK, InfNNGP

torch.manual_seed(10)
LATENT_DIM = 32

#FashionMNIST classes
classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot')

def load_data(batch_size=256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.RandomResizedCrop(size=(28,28),antialias=True),
        # transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize((0.5,), (0.5,))  
    ])
    dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    train_data, test_data = random_split(dataset, [0.95, 0.05])
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    # test_dataloader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)

    test_indices = list(range(0,len(test_data)))
    test_subset = torch.utils.data.Subset(test_data, test_indices[:5000])
    test_dataloader = DataLoader(test_subset, batch_size=len(test_subset), shuffle=False)

    num_classes = len(dataset.classes)
    print("Train size : {}".format(len(train_data)))
    print("Num classes : {}".format(len(dataset.classes)))
    num_data = len(train_data)
    
    return train_dataloader, train_dataloader, test_dataloader, num_data, num_classes



class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


# --- Neural Network with Soft Labels ---
class SimpleNNSoft(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNNSoft, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self, x):
        return self.fc(x)


# --- Neural Network with Hard Labels ---
class SimpleNNHard(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNNHard, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )
    def forward(self, x):
        return self.fc(x)

# Modified SparseGPR that uses the autoencoder for inducing points.
# (Note: latent_dim is re-set to 10 internally in your original code;
# here we pass it from the hyperparameters so that it matches the autoencoder.)
class LatentSparseGPR(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, latent_dim, num_classes):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(-2), batch_shape=torch.Size([latent_dim])
        )
        variational_strategy = gpytorch.variational.LMCVariationalStrategy(
            gpytorch.variational.VariationalStrategy(
                self, inducing_points, variational_distribution, learn_inducing_locations=True
            ),
            num_tasks=num_classes,
            num_latents=latent_dim,
            latent_dim=-1
        )
        super(LatentSparseGPR, self).__init__(variational_strategy)
        self.num_classes = num_classes
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=torch.Size([latent_dim]))
        # self.covar_module = gpytorch.kernels.ScaleKernel(
        #     gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])),
        #     batch_shape=torch.Size([latent_dim])
        # )
        # self.covar_module = NTK()
        self.covar_module = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])) + InfNNGP(batch_shape=torch.Size([latent_dim]))
        # self.covar_module = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])) + InfNTK(batch_shape = torch.Size([latent_dim]))

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x, output_dim=self.num_classes)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def train_autoencoder(autoencoder, dataloader, num_epochs=50, lr=1e-3):
    ae_optimizer = optim.Adam(autoencoder.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    ae_losses = []
    for epoch in tqdm(range(num_epochs)):
        autoencoder.train()
        for batch, (train_x, train_y) in enumerate(dataloader):
            ae_optimizer.zero_grad()
            # Flatten images
            train_x = train_x.view(train_x.size(0), -1)
            train_x = train_x.to(torch.float32).cuda()
            train_y = train_y.cuda()
            _, decoded = autoencoder(train_x)
            loss = loss_fn(decoded, train_x)
            loss.backward()
            ae_optimizer.step()
            ae_losses.append(loss.item())
        if epoch % 1 == 0:
            # print(f"AE Epoch {epoch}: Loss: {loss.item():.4f}")
            print(f"AE Epoch {epoch}: Loss: {ae_losses[-1]:.4f}")
    return ae_losses


"""
# randomly sample the same number of points from each class
def per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes):
    if inducing_size%num_classes != 0:
        raise ValueError(f'Number of inducing points {inducing_size} must be divisible by the number of classes {num_classes}.')
    num_points_per_class = inducing_size // num_classes
    unique_classes = torch.unique(labels_list_tensor)
    
    inducing_points_list = []
    inducing_labels_list = []

    for c in unique_classes:
        class_points = latent_x_list_tensor[np.where(labels_list_tensor == c)[0]]
        print("Class points shape : ", class_points.size())
        if num_points_per_class > 1:
            # class_points = class_points[None,:,:]
            
            class_points = class_points.detach().cpu()
            # ind = np.random.choice(np.where(labels_list_tensor == c)[0], num_points_per_class, replace=False)
            ind = torch.randperm(len(class_points))[:num_points_per_class]
            sampled_points = class_points[ind,:]
            inducing_points_list.extend(sampled_points)
            inducing_labels_list.extend([c]*num_points_per_class)
        else:
            inducing_points_list.extend(class_points.mean(0))
            inducing_labels_list.extend([c])

    return torch.from_numpy(np.array(inducing_points_list)), torch.from_numpy(np.array(inducing_labels_list))
"""

#  sample the same number of points from each class : each point is a cluster center for the given class/subclass
def per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes):
    if inducing_size%num_classes != 0:
        raise ValueError(f'Number of inducing points {inducing_size} must be divisible by the number of classes {num_classes}.')
    num_points_per_class = inducing_size // num_classes
    unique_classes = torch.unique(labels_list_tensor)
    
    inducing_points_list = []
    inducing_labels_list = []

    for c in unique_classes:
        class_points = latent_x_list_tensor[np.where(labels_list_tensor == c)[0]]
        print("Class points shape : ", class_points.size())
        if num_points_per_class > 1:
            class_points = class_points[None,:,:]
            model = KMeans(init_method='k-means++', tol=0.0001, n_clusters=num_points_per_class)
            result = model(class_points)
            class_centers = result.centers
            inducing_points_list.extend(class_centers.cpu())
            inducing_labels_list.extend([c]*num_points_per_class)
        else:
            inducing_points_list.extend(class_points.mean(0))
            inducing_labels_list.extend([c])

    return torch.from_numpy(np.array(inducing_points_list)), torch.from_numpy(np.array(inducing_labels_list))



def train_gp(latent_gpr, likelihood, gp_dataloader, gp_test_dataloader, num_data,num_epochs=20, lr=1e-2):
    gp_optimizer = optim.AdamW(
    list(latent_gpr.parameters())+list(likelihood.parameters()), 
    lr=lr, 
    weight_decay=1e-3)
    scheduler = optim.lr_scheduler.StepLR(gp_optimizer, step_size=50, gamma=0.1)
    mll = gpytorch.mlls.VariationalELBO(likelihood, latent_gpr, num_data=num_data)
    gp_losses = []
    best_accuracy = 0

    start_time = time.time()
    for epoch in tqdm(range(num_epochs)):
        latent_gpr.train()
        likelihood.train()
        scheduler.step()
        for batch, (latent_x, train_y)in enumerate(gp_dataloader):
            latent_x = latent_x.cuda()
            train_y = train_y.cuda()
            gp_optimizer.zero_grad()
            # latent_x = latent_x.float()
            # print(f"latent_x type : {latent_x.type()}")
            output = latent_gpr(latent_x)
            loss = -mll(output, train_y)
            # loss += nn.CrossEntropyLoss()(likelihood(output).probs.mean(0), train_y)
            loss.backward()
            gp_optimizer.step()
            gp_losses.append(loss.item())


        if epoch % 5 == 0:
            latent_gpr.eval()
            likelihood.eval()
            accuracies = []

            with torch.no_grad():
                for _, (latent_x_test, test_y) in enumerate(gp_test_dataloader):
                    latent_x_test = latent_x_test.cuda()
                    test_y = test_y.cuda()
                    output = latent_gpr(latent_x_test)
                    pred_probs = likelihood(output).probs.mean(0)
                    predictions = pred_probs.argmax(-1)
                    # accuracy = (predictions == test_y).float().mean().item()
                    accuracy = (predictions == test_y).float()
                    accuracies.extend(accuracy.cpu())
                    if np.mean(accuracies)> best_accuracy:
                        torch.save(latent_gpr.state_dict(), "models/infnngpfashion_gpr.pt")
                        torch.save(likelihood.state_dict(), "models/infnngpfashion_likelihood.pt")
                        best_accuracy = np.mean(accuracies)
            print(f"GP Epoch {epoch}: Loss: {gp_losses[-1]:.4f}, Accuracy: {np.mean(accuracies):.4f}, Time elapsed : {time.time() - start_time}")
        
    return gp_losses, best_accuracy

def train_neural_network(input_dim, train_x, train_y, test_dataloader, num_epochs=500, lr=1e-3):
    nn_model = SimpleNNSoft(input_dim, 10).cuda().double()
    nn_optimizer = optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.KLDivLoss(reduction='batchmean')
    # criterion = nn.CrossEntropyLoss()
    nn_losses = []
    nn_accuracies = []
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        # scheduler.step()
        nn_model.train()
        nn_optimizer.zero_grad()
        outputs = nn_model(train_x)
        # loss = criterion(nn.functional.log_softmax(outputs, dim=1), train_y)
        loss = criterion(torch.log(outputs), train_y)
        # loss = criterion(outputs, train_y)
        loss.backward()
        nn_optimizer.step()
        nn_losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            train_accuracies = []
            nn_model.eval()
            with torch.no_grad():
                for _, (test_x, test_y) in enumerate(test_dataloader):
                    test_x = test_x.view(test_x.size(0), -1)
                    test_x = test_x.cuda().double()
                    test_y = test_y.cuda()
                    outputs = nn_model(test_x)
                    predictions = outputs.argmax(-1)
                    accuracy = (predictions == test_y).float().mean().item()
                    nn_accuracies.append(accuracy)
                    print(f"Soft NN Epoch {epoch+1}: Loss: {loss.item():.4f}, Test Accuracy: {accuracy:.4f}")
        best_accuracy = max(nn_accuracies) if len(nn_accuracies) else 0.0
    
    return nn_losses, best_accuracy


def train_neural_network_hard(input_dim, train_x, train_y, test_dataloader, num_epochs=500, lr=1e-3):
    nn_model = SimpleNNHard(input_dim, 10).cuda().double()
    # nn_model = SimpleNNHard(LATENT_DIM, 10).cuda()
    nn_optimizer = optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-2)
    # criterion = nn.KLDivLoss(reduction='batchmean')
    criterion = nn.CrossEntropyLoss()
    nn_losses = []
    nn_accuracies = []
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        # scheduler.step()
        nn_model.train()
        nn_optimizer.zero_grad()
        outputs = nn_model(train_x)
        out_label = outputs.argmax(-1)
        train_label = train_y.argmax(-1)
        loss = criterion(outputs, train_y)
        loss.backward()
        nn_optimizer.step()
        nn_losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            train_accuracies = []
            nn_model.eval()
            with torch.no_grad():
                for _, (test_x, test_y) in enumerate(test_dataloader):
                    # test_x = torch.nn.functional.normalize(test_x) # Restricting to the unit hypersphere
                    test_x = test_x.view(test_x.size(0), -1)
                    test_x = test_x.cuda().double()
                    test_y = test_y.cuda()
                    outputs = nn_model(test_x)
                    predictions = outputs.argmax(-1)
                    accuracy = (predictions == test_y).float().mean().item()
                    nn_accuracies.append(accuracy)
                    print(f"Hard NN Epoch {epoch+1}: Loss: {loss.item():.4f}, Test Accuracy: {accuracy:.4f}")
        best_accuracy = max(nn_accuracies) if len(nn_accuracies) else 0.0
    
    return nn_losses, best_accuracy



import seaborn as sns

def generate_tsne_cifar10(features, labels, n_components=2, perplexity=30, random_state=42, device="cpu"):
    """
    Generates and plots a t-SNE visualization of CIFAR-10 data using a given PyTorch model.
    """

    features = np.array(features)
    labels = np.array(labels)

    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
    tsne_results = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))

    if n_components == 2:
        sns.scatterplot(x=tsne_results[:, 0], y=tsne_results[:, 1], hue=labels, palette=sns.color_palette("muted", len(np.unique(labels))))
        plt.title(f't-SNE visualization of fashion features (perplexity={perplexity})')
    elif n_components == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(tsne_results[:, 0], tsne_results[:, 1], tsne_results[:, 2], c=labels, cmap=plt.cm.get_cmap("viridis", len(np.unique(labels))))
        ax.set_title(f'3D t-SNE visualization of fashion features (perplexity={perplexity})')
        legend1 = ax.legend(*scatter.legend_elements(), title="Classes")
        ax.add_artist(legend1)

    plt.savefig("fashion/tsne.pdf", dpi=200)
    plt.show()


def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')
    plt.savefig("fashion/learned_fashion_images.pdf", bbox_inches='tight', pad_inches=0)
    plt.show()
    plt.close()



def main():
    # train_x, train_y = load_data()
    train_dataloader,  ae_dataloader, test_dataloader, num_data, num_classes = load_data()
    train_x, _ = next(iter(train_dataloader))
    train_x = train_x.view(train_x.size(0), -1)
    DIMS = train_x.shape[1]
    print("DIMS : ", DIMS)

    
    pca = PCA(n_components=LATENT_DIM)


    #maintain a list of batchwise latent representations
    latent_x_list = []
    labels_list = []
    latent_x_list_pca = []

    #for testing
    latent_x_list_test = []
    labels_list_test = []

    for _, (train_x, train_y) in enumerate(train_dataloader):
        train_x = train_x.view(train_x.size(0), -1)
        # train_x = train_x.to(torch.float32).cuda()
        # latent_x, _ = autoencoder(train_x)
        latent_x_list.extend(train_x.cpu().numpy())
        labels_list.extend(train_y.cpu())

    start_time = time.time()
    pca.fit(latent_x_list)
    latent_x_list_pca.extend(pca.transform(latent_x_list))
    print(f"pca time : {time.time() - start_time}")

    for _, (test_x, test_y) in enumerate(test_dataloader):
        test_x = test_x.view(test_x.size(0), -1)
        latent_x_list_test.extend(pca.transform(test_x.cpu().numpy()))
        labels_list_test.extend(test_y.cpu())

    latent_x_list_tensor = torch.from_numpy(np.array(latent_x_list_pca,dtype=float))
    labels_list_tensor = torch.from_numpy(np.array(labels_list,dtype=int))
    print("autoencode output latent_x shape : ", latent_x_list_tensor.size())

    # generate_tsne_cifar10(latent_x_list, labels_list, n_components=2, perplexity=30, random_state=42, device="cpu")

    latent_x_list_test_tensor = torch.from_numpy(np.array(latent_x_list_test,dtype=float))
    labels_list_test_tensor = torch.from_numpy(np.array(labels_list_test,dtype=int))

    gp_dataset = TensorDataset(latent_x_list_tensor, labels_list_tensor)
    gp_dataloader = DataLoader(gp_dataset, batch_size=128, shuffle=True)

    gp_test_dataset = TensorDataset(latent_x_list_test_tensor, labels_list_test_tensor)
    gp_test_dataloader = DataLoader(gp_test_dataset, batch_size=5000, shuffle=False)

    gp_iterations = [200]
    inducing_sizes = [10, 100, 500]  # Adjust number of inducing points
    for iteration in gp_iterations:
        for inducing_size in inducing_sizes:
            inducing_points, inducing_labels = per_class_inducing_points(inducing_size, latent_x_list_tensor, labels_list_tensor, num_classes)

            inducing_points = inducing_points.cuda()
            inducing_labels = inducing_labels.cuda()

            inducing_points = inducing_points.reshape([inducing_size, LATENT_DIM])
            inducing_labels = inducing_labels.reshape([inducing_size])
            print("Inducing point size : ", inducing_points.size())
            print("Inducing labels size : ", inducing_labels.size())

            latent_gpr = LatentSparseGPR(inducing_points, LATENT_DIM, num_classes).cuda().double()
            likelihood = gpytorch.likelihoods.SoftmaxLikelihood(num_classes=num_classes, num_features=num_classes, mixing_weights=None).cuda().double()
         

            gp_start_time = time.time()
            gp_losses, best_gp_accuracy = train_gp(latent_gpr, likelihood, gp_dataloader, gp_test_dataloader, num_data, num_epochs=iteration)
            gp_end_time = time.time()
            print(f"GP Training Time: {gp_end_time - gp_start_time:.2f} seconds")
            # Clear GPU memory
            torch.cuda.empty_cache()

            print(f"Distillation done ! Training downstream model ...")
            latent_gpr.load_state_dict(torch.load("models/infnngpfashion_gpr.pt"))
            likelihood.load_state_dict(torch.load("models/infnngpfashion_likelihood.pt"))
            with torch.no_grad():
                latent_gpr.eval()
                likelihood.eval()
                inducing_points_latent = latent_gpr.variational_strategy.base_variational_strategy.inducing_points.view(-1, LATENT_DIM) 
                inducing_points_latent = inducing_points_latent.view(inducing_size, LATENT_DIM)
                # decoded_inducing_points = autoencoder.decoder(inducing_points_latent)
                decoded_inducing_points = pca.inverse_transform(inducing_points_latent.cpu().numpy())
                decoded_inducing_points = torch.from_numpy(decoded_inducing_points)
                latent_inducing = latent_gpr(inducing_points_latent) #.view(-1, latent_dim))  # [latent_dim * inducing_size]
                inducing_soft_labels = likelihood(latent_inducing).probs.mean(0)


            # decoded_inducing_points = decoded_inducing_points.unflatten(-1,(1,28,28))

            # imshow(make_grid(decoded_inducing_points.cpu(), nrow=10))

            nn_losses, best_accuracy_downstream_soft = train_neural_network(DIMS, decoded_inducing_points.cuda(), inducing_soft_labels, test_dataloader)
            nn_losses, best_accuracy_downstream_hard = train_neural_network_hard(DIMS, decoded_inducing_points.cuda(), inducing_soft_labels, test_dataloader)

            print(f"Training Size : {num_data}")
            # print(f"Full Training Time : {time_full_stop - time_full_start}")
            # print(f"Full Training Accuracy : {best_accuracy_full}")
            print(f"Best GP Accuracy : {best_gp_accuracy}")
            print(f"Distillation Time : {gp_end_time - gp_start_time}")
            print(f"Best downstream Accuracy(Soft) : {best_accuracy_downstream_soft}")
            print(f"Best downstream Accuracy(Hard) : {best_accuracy_downstream_hard}")

if __name__ == "__main__":
    main()

