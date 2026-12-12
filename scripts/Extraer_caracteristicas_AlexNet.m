%% =========================================================
%  EXTRACCION DE CARACTERISTICAS PROFUNDAS CON ALEXNET
%  (preentrenada en ImageNet, SIN reentrenar)
% ==========================================================
%
% La red NO se entrena con las imagenes del estudio. Solo se usa
% como extractor fijo de caracteristicas, por lo que ninguna
% etiqueta influye en los vectores y se evita la fuga de
% informacion durante la validacion cruzada en WEKA.
%
% Requisito: Deep Learning Toolbox y el paquete
% "Deep Learning Toolbox Model for AlexNet Network"
% (Home > Add-Ons > buscar "AlexNet").
%
% Entradas:  DATASET\1  -> imagenes ANORMALES (645)
%            DATASET\2  -> imagenes NORMALES  (382)
% Salidas:   AlexNet_fc7_ImageNet.arff   (para WEKA)
%            AlexNet_fc7_ImageNet_archivos.csv (orden de las imagenes)
%
% Coloca este script en la carpeta MANUSCRITO (junto a DATASET)
% y ejecutalo con Run.
% ==========================================================

clc; clear; close all;

%% 1. RUTAS
carpetaBase = fileparts(mfilename('fullpath'));
if isempty(carpetaBase), carpetaBase = pwd; end

carpetaAnormales = fullfile(carpetaBase,'DATASET','1');
carpetaNormales  = fullfile(carpetaBase,'DATASET','2');

assert(isfolder(carpetaAnormales),'No existe DATASET\1');
assert(isfolder(carpetaNormales), 'No existe DATASET\2');

%% 2. CARGAR IMAGENES Y ETIQUETAS
ext = {'.jpg','.jpeg','.png','.bmp'};
imdsA = imageDatastore(carpetaAnormales,'FileExtensions',ext);
imdsN = imageDatastore(carpetaNormales, 'FileExtensions',ext);

archivos  = [imdsA.Files; imdsN.Files];
etiquetas = [repmat("Anormal",numel(imdsA.Files),1); ...
             repmat("Normal", numel(imdsN.Files),1)];

imds = imageDatastore(archivos);
imds.Labels = categorical(etiquetas);

fprintf('Anormales: %d | Normales: %d | Total: %d\n', ...
    numel(imdsA.Files), numel(imdsN.Files), numel(archivos));

%% 3. ALEXNET PREENTRENADA (NO SE REENTRENA)
net = alexnet;                         % pesos de ImageNet
inputSize = net.Layers(1).InputSize;   % 227 x 227 x 3

augimds = augmentedImageDatastore(inputSize(1:2), imds, ...
    'ColorPreprocessing','gray2rgb');

%% 4. EXTRAER CAPA fc7 (4096 caracteristicas por imagen)
capa = 'fc7';
fprintf('Extrayendo caracteristicas de la capa %s...\n', capa);
tic;
F = activations(net, augimds, capa, ...
    'OutputAs','rows', 'MiniBatchSize',32);
F = double(F);
fprintf('Listo en %.1f s. Matriz: %d x %d\n', toc, size(F,1), size(F,2));

%% 5. VERIFICACION: las filas deben ser distintas
numFilasUnicas = size(unique(round(F,6),'rows'),1);
numColsConstantes = sum(std(F,0,1) == 0);
fprintf('Filas unicas: %d de %d\n', numFilasUnicas, size(F,1));
fprintf('Columnas constantes: %d de %d\n', numColsConstantes, size(F,2));
if numFilasUnicas < 0.9*size(F,1)
    warning(['Muchas filas repetidas: revisar las imagenes ' ...
             'antes de usar el ARFF.']);
end

%% 6. ESCRIBIR ARFF PARA WEKA
nombreArff = fullfile(carpetaBase,'AlexNet_fc7_ImageNet.arff');
fid = fopen(nombreArff,'w');
fprintf(fid,'@relation AlexNet_fc7_ImageNet\n\n');
for j = 1:size(F,2)
    fprintf(fid,'@attribute Alex_%d numeric\n', j);
end
fprintf(fid,'@attribute class {Anormal,Normal}\n\n@data\n');
formato = [repmat('%.8g,',1,size(F,2)) '%s\n'];
for i = 1:size(F,1)
    fprintf(fid, formato, F(i,:), etiquetas(i));
end
fclose(fid);
fprintf('ARFF guardado: %s\n', nombreArff);

%% 7. GUARDAR ORDEN DE ARCHIVOS (trazabilidad)
[~,nom,ex] = cellfun(@fileparts, archivos, 'UniformOutput',false);
T = table((1:numel(archivos))', strcat(nom,ex), etiquetas, ...
    'VariableNames',{'Fila','Archivo','Clase'});
writetable(T, fullfile(carpetaBase,'AlexNet_fc7_ImageNet_archivos.csv'));

fprintf('\nProceso terminado.\n');
