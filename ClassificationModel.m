clc;
clear;
close all;

%% 1. Veri Setinin Yüklenmesi ve Bölünmesi
baseDir = "C:\Users\hanin\Downloads\Final\Final Training Data"; % Kendi veri seti klasörünü yazmalısın

imds = imageDatastore(baseDir, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Python'daki validation_split=0.2 mantığı: %80 Eğitim, %20 Doğrulama+Test
% Python kodunda doğrulama setinin yarısını test yaptığı için oranlar: %80 Eğitim, %10 Doğrulama, %10 Test
[imdsTrain, imdsValAndTest] = splitEachLabel(imds, 0.80, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsValAndTest, 0.50, 'randomized');

% Görselleri EfficientNet-B0 için 224x224 boyutuna otomatik yeniden boyutlandırma
imgSize = [224, 224, 3];
augimdsTrain = augmentedImageDatastore(imgSize, imdsTrain);
augimdsVal   = augmentedImageDatastore(imgSize, imdsVal);
augimdsTest  = augmentedImageDatastore(imgSize, imdsTest);


%% 2. EfficientNet-B0 Modelinin Özelleştirilmesi
% MATLAB'de 'none' ağırlık seçildiğinde fonksiyon doğrudan bir LayerGraph döndürür.
lgraph = efficientnetb0('Weights', 'none'); 

numClasses = numel(categories(imds.Labels)); % Sınıf sayısı: 4

% Yeni başlık katmanlarımızı tanımlıyoruz (Python ile birebir aynı)
newLayers = [
    globalAveragePooling2dLayer('Name', 'new_gap')
    batchNormalizationLayer('Name', 'new_bn')
    dropoutLayer(0.2, 'Name', 'new_dropout')
    fullyConnectedLayer(numClasses, 'Name', 'new_fc')
    softmaxLayer('Name', 'new_softmax')
    classificationLayer('Name', 'new_classoutput')
];

% Orijinal modelin ucundaki eski katmanları temizliyoruz
lgraph = removeLayers(lgraph, {'efficientnet-b0|model|head|global_average_pooling2d|GlobAvgPool', ...
                               'efficientnet-b0|model|head|dense|MatMul', ...
                               'Softmax', ...
                               'classification'});

% Yeni katmanlarımızı grafiğe ekliyoruz
lgraph = addLayers(lgraph, newLayers);

% Yeni katmanları modelin en son açıkta kalan ucuna (MulLayer) sıkıca bağlıyoruz
lgraph = connectLayers(lgraph, 'efficientnet-b0|model|head|MulLayer', 'new_gap');

%% 3. Eğitim Ayarları (Training Options & Early Stopping)
% Python'daki EarlyStopping(patience=3) özelliğini 'ValidationPatience' ile sağlıyoruz
options = trainingOptions('adam', ...
    'MiniBatchSize', 32, ...
    'MaxEpochs', 1, ...
    'ValidationData', augimdsVal, ...
    'ValidationFrequency', 10, ...  % Kaç iterasyonda bir doğrulama yapılacağı
    'ValidationPatience', 3, ...    % 3 doğrulama boyunca val_loss düşmezse durur (Early Stopping)
    'InitialLearnRate', 1e-3, ...
    'Plots', 'training-progress', ... % Eğitim esnasında canlı grafikleri (Learning Curve) çizer
    'Verbose', true);

%% 4. Modelin Eğitilmesi
fprintf('Model eğitiliyor...\n');
[trainedNet, trainInfo] = trainNetwork(augimdsTrain, lgraph, options);

%% 5. Test Verisi ile Performans Ölçümü
fprintf('Model test ediliyor...\n');
[YPred, scores] = classify(trainedNet, augimdsTest);
YTrue = imdsTest.Labels;

testAccuracy = sum(YPred == YTrue) / numel(YTrue);
fprintf('\nTest Doğruluğu: %%%.2f\n', testAccuracy * 100);

%% 6. Karmaşıklık Matrisi (Confusion Matrix)
figure('Name', 'Hangi Hastalıklar Karışıyor?');
confusionchart(YTrue, YPred, ...
    'Title', 'Karmaşıklık Matrisi', ...
    'ColumnSummary', 'column-normalized', ...
    'RowSummary', 'row-normalized');

%% 7. Modeli Kaydetme
save('asma_hastalik_modeli_final.mat', 'trainedNet');
fprintf('Model başarıyla kaydedildi!\n');