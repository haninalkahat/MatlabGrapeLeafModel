
%% 1. Veri Seti Yolunu Tanımla (Kendi klasör yolunu yazmalısın)
baseDir = "C:\Users\hanin\Downloads\Final\Final Training Data"; % Örn: "C:\Users\hanin\Downloads\Final Training Data"

imds = imageDatastore(baseDir, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Dünküyle tamamen aynı seed ve oranlarda bölüyoruz (Sonuçlar birebir aynı çıkacak)
[imdsTrain, imdsValAndTest] = splitEachLabel(imds, 0.80, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsValAndTest, 0.50, 'randomized');

imgSize = [224, 224, 3];
augimdsTest  = augmentedImageDatastore(imgSize, imdsTest);

%% 2. Kurtardığımız Hazır Modeli Hafızaya Yükleme
% OneDrive Masaüstüne kaydettiğimiz model dosyasını çağırıyoruz
load('C:\Users\hanin\OneDrive\Desktop\asma_hastalik_modeli_final.mat'); 

%% 3. Test Verilerini Sınıflandırma (YPred Değişkenini Yeniden Oluşturma)
fprintf('Model test verilerini inceliyor, grafikler hazırlanıyor...\n');
[YPred, scores] = classify(trainedNet, augimdsTest);
YTrue = imdsTest.Labels;

testAccuracy = sum(YPred == YTrue) / numel(YTrue);
fprintf('\n>>> TEST DOĞRULUĞU: %%%.2f <<<\n', testAccuracy * 100);

%% 4. KAPANAN KARMAŞIKLIK MATRİSİNİ GERİ AÇMA
figure('Name', 'Model Performans Analizi');
confusionchart(YTrue, YPred, ...
    'Title', 'Asma Hastalıkları Karmaşıklık Matrisi', ...
    'ColumnSummary', 'column-normalized', ...
    'RowSummary', 'row-normalized');





numClasses = numel(categories(YTrue));
YTrueCategorical = dummyvar(double(YTrue)); % Gerçek etiketleri tekli matrise çevir (One-Hot)

figure('Name', 'Eğitim Sonrası Doğruluk Performansı');
% Sınıfların tek tek başarı oranlarını çubuk grafik olarak gösterelim
classNames = categories(YTrue);
classAcc = zeros(numClasses, 1);
for i = 1:numClasses
    classIdx = (YTrue == classNames{i});
    classAcc(i) = sum(YPred(classIdx) == YTrue(classIdx)) / sum(classIdx) * 100;
end

bar(classAcc, 'FaceColor', [0.2 0.6 0.8]);
set(gca, 'XTickLabel', classNames);
ylabel('Doğruluk Oranı (%)');
title('Hastalık Sınıflarına Göre Modelin Başarı Yüzdesi');
grid on;
ylim([0 100]);

% Çubukların üzerine yüzdelerini yazalım
for i = 1:numClasses
    text(i, classAcc(i) + 2, [num2str(classAcc(i), '%.1f') '%'], 'HorizontalAlignment', 'center');
end