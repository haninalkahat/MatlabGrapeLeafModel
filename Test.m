clc;
clear;
close all;

%% 1. Eğitilmiş Modeli Yükleme
% Kaydettiğin dosya yolunu tam olarak yazmalısın
modelYolu = 'C:\Users\hanin\OneDrive\Desktop\asma_hastalik_modeli_final.mat';
load(modelYolu); % Bu komut 'trainedNet' nesnesini hafızaya yükler

%% 2. Test Etmek İstediğin Yeni Fotoğrafı Yükleme
% Tahmin etmek istediğin asma yaprağı fotoğrafının yolunu buraya yaz
yeniResimYolu = 'C:\Users\hanin\Downloads\indir.jpg'; 
img = imread(yeniResimYolu);

%% 3. Fotoğrafı Modelin Giriş Boyutuna Getirme
% EfficientNet-B0 resimleri 224x224 boyutunda ister.
% Eğer resmin boyutu farklıysa yeniden boyutlandırıyoruz:
imgResized = imresize(img, [224, 224]);

%% 4. Model ile Tahmin (Sınıflandırma) Yapma
% 'classify' fonksiyonu resmi inceler ve en yüksek olasılıklı sınıfı (etiketi) döner
[tahminEdilenSinif, olasiliklar] = classify(trainedNet, imgResized);

%% 5. Sonucu Ekrana Yazdırma ve Görselleştirme
% Tahmin sonucunu komut penceresine yazdıralım
fprintf('\n======================================\n');
fprintf('MODELİN TAHMİNİ: %s\n', string(tahminEdilenSinif));
fprintf('Güven Oranı (Olasılık): %%%.2f\n', max(olasiliklar) * 100);
fprintf('======================================\n');

% Resmi ekranda gösterip üzerine tahmini yazdıralım
figure;
imshow(img);
title(['Tahmin: ' string(tahminEdilenSinif) ' (%%' num2str(max(olasiliklar)*100, '%.2f') ')']);