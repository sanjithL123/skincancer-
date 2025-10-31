% morphological_skin_cancer_final.m
% Robust morphological image classification pipeline for skin lesions (SVM)
% - Automatically finds or creates dataset folder
% - Extracts morphological features
% - Trains an SVM classifier (fitcecoc)
% - Allows user to test a single image
% Requirements: Image Processing Toolbox, Statistics and Machine Learning Toolbox

clc; clear; close all;
try
    %% ------------------- Locate base folder & dataset -------------------
    scriptFullPath = mfilename('fullpath');
    if ~isempty(scriptFullPath)
        baseFolder = fileparts(scriptFullPath);
    else
        baseFolder = pwd;
    end

    
    defaultDatasetPath = fullfile(baseFolder, 'dataset');

    if isfolder(defaultDatasetPath)
        datasetPath = defaultDatasetPath;
        fprintf('✅ Found dataset folder: %s\n', datasetPath);
    else
        fprintf('Dataset folder not found at "%s".\n', defaultDatasetPath);
        uiChoice = questdlg('Dataset not found. Select or create a dataset?', ...
            'Dataset missing', 'Select Folder','Create Template','Cancel','Select Folder');
        switch uiChoice
            case 'Select Folder'
                sel = uigetdir(baseFolder, 'Select dataset folder');
                if sel == 0
                    fprintf('No folder selected. Creating template dataset.\n');
                    datasetPath = defaultDatasetPath;
                    createPlaceholderDataset(datasetPath);
                else
                    datasetPath = sel;
                    fprintf('Using selected dataset: %s\n', datasetPath);
                end
            case 'Create Template'
                datasetPath = defaultDatasetPath;
                createPlaceholderDataset(datasetPath);
            otherwise
                fprintf('Operation cancelled. Creating template dataset for testing.\n');
                datasetPath = defaultDatasetPath;
                createPlaceholderDataset(datasetPath);
        end
    end

    % Check subfolders and images
    classFolders = dir(fullfile(datasetPath, '*'));
    classFolders = classFolders([classFolders.isdir] & ~ismember({classFolders.name}, {'.','..'}));
    hasImages = false;
    for k=1:numel(classFolders)
        files = dir(fullfile(datasetPath, classFolders(k).name, '*.*'));
        for f=1:numel(files)
            [~,~,ext] = fileparts(files(f).name);
            if ismember(lower(ext), {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
                hasImages = true;
                break;
            end
        end
        if hasImages, break; end
    end
    if ~hasImages || isempty(classFolders)
        fprintf('No images found — creating template dataset.\n');
        createPlaceholderDataset(datasetPath);
    end

    %% ------------------- Load images -------------------
    imds = imageDatastore(datasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
    if isempty(imds.Files)
        error('No images found after final check. Please add images into subfolders of %s', datasetPath);
    end

    tbl = countEachLabel(imds);
    disp('Label counts found:');
    disp(tbl);

    %% ------------------- Feature extraction -------------------
    fprintf('Extracting morphological features from %d images...\n', numel(imds.Files));
    featureNames = {'Area','Perimeter','Eccentricity','Solidity','Extent','MajorAxisLength','MinorAxisLength','Roundness'};
    features = zeros(numel(imds.Files), numel(featureNames));
    labels = strings(numel(imds.Files),1);

    for i = 1:numel(imds.Files)
        img = readimage(imds, i);
        imgSmall = imresize(img, [256 256]);
        gray = im2gray(imgSmall);
        gray = imadjust(gray);

        bw = imbinarize(gray, 'adaptive', 'Sensitivity', 0.45);
        bw = imcomplement(bw);
        bw = imfill(bw, 'holes');
        bw = bwareaopen(bw, 200);
        se = strel('disk',5);
        bw = imopen(bw, se);
        bw = imclose(bw, se);

        if ~any(bw(:))
            level = graythresh(gray);
            bw = imbinarize(gray, level);
            bw = imcomplement(bw);
            bw = imfill(bw, 'holes');
            bw = bwareaopen(bw, 50);
        end

        cc = bwconncomp(bw);
        if cc.NumObjects == 0
            props = [];
        else
            statsAll = regionprops(cc, 'Area');
            [~, idxMax] = max([statsAll.Area]);
            mask = false(size(bw));
            mask(cc.PixelIdxList{idxMax}) = true;
            props = regionprops(mask, 'Area','Perimeter','Eccentricity','Solidity','Extent','MajorAxisLength','MinorAxisLength');
        end

        if isempty(props)
            featVec = zeros(1,numel(featureNames));
        else
            area = props.Area;
            perim = max(props.Perimeter, eps);
            roundness = 4*pi*area/(perim^2);
            featVec = [props.Area, props.Perimeter, props.Eccentricity, props.Solidity, props.Extent, props.MajorAxisLength, props.MinorAxisLength, roundness];
        end
        features(i,:) = featVec;
        labels(i) = string(imds.Labels(i));
    end

    featureTable = array2table(features, 'VariableNames', featureNames);
    featureTable.Label = categorical(labels);
    fprintf('Feature extraction completed.\n');

    %% ------------------- Train/Test split -------------------
    cv = cvpartition(featureTable.Label, 'HoldOut', 0.2);
    trainIdx = training(cv);
    testIdx = test(cv);

    XTrain = featureTable{trainIdx, featureNames};
    YTrain = featureTable.Label(trainIdx);

    XTest = featureTable{testIdx, featureNames};
    YTest = featureTable.Label(testIdx);

    %% ------------------- Train classifier -------------------
    fprintf('Training SVM classifier...\n');
    tStart = tic;
    t = templateSVM('Standardize', true, 'KernelFunction', 'linear');
    model = fitcecoc(XTrain, YTrain, 'Learners', t, 'Coding', 'onevsall', ...
        'ClassNames', categories(featureTable.Label));
    trainTime = toc(tStart);
    fprintf('Training completed in %.2f seconds.\n', trainTime);

    %% ------------------- Evaluate model -------------------
    if ~isempty(XTest)
        YPred = predict(model, XTest);

        % ✅ FIX: ensure both are categorical
        if ~iscategorical(YPred), YPred = categorical(YPred); end
        if ~iscategorical(YTest), YTest = categorical(YTest); end

        acc = mean(YPred == YTest) * 100;
        fprintf('Test Accuracy: %.2f%% (%d test samples)\n', acc, numel(YTest));

        figure('Name','Confusion Matrix','NumberTitle','off');
        confusionchart(YTest, YPred);
        title(sprintf('Morphological SVM Classification - Accuracy: %.2f%%', acc));
    else
        fprintf('No held-out test samples available.\n');
    end

    %% ------------------- Save model -------------------
    saveFile = fullfile(baseFolder, 'morphological_skin_model.mat');
    save(saveFile, 'model', 'featureNames');
    fprintf('Model saved to: %s\n', saveFile);

    %% ------------------- Predict single image -------------------
    fprintf('Select an image to classify (Cancel to skip)...\n');
    [file, path] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff', 'Image files'}, 'Select Image');
    if isequal(file,0)
        fprintf('No image selected. Program complete.\n');
        return;
    end
    selImgPath = fullfile(path, file);
    img = imread(selImgPath);
    feat = extractFeaturesFromImage(img);

    if all(feat == 0)
        warning('Segmentation failed — features are zero. Prediction may be unreliable.');
    end
    predLabel = predict(model, feat);
    fprintf('Predicted Label: %s\n', string(predLabel));

    figure('Name','Prediction Result','NumberTitle','off');
    subplot(1,2,1); imshow(img); title('Input Image');
    subplot(1,2,2);
    mask = createMaskFromImage(img);
    imshow(mask); title(sprintf('Predicted: %s', string(predLabel)));

catch ME
    fprintf(2,'Error occurred:\n%s\n\n', ME.message);
    for k=1:numel(ME.stack)
        fprintf(2,'  In %s at line %d\n', ME.stack(k).file, ME.stack(k).line);
    end
end

%% ------------------- Helper Functions -------------------
function createPlaceholderDataset(destFolder)
    if ~isfolder(destFolder), mkdir(destFolder); end
    classes = {'Melanoma','Nevus','BasalCellCarcinoma','SquamousCellCarcinoma'};
    for c=1:numel(classes)
        clsFolder = fullfile(destFolder, classes{c});
        if ~isfolder(clsFolder), mkdir(clsFolder); end
        for k=1:6
            I = uint8(ones(256,256)*200);
            switch c
                case 1, bw = drawRandomBlob(256, 12+k*2, 0.5+0.05*k, 0.6);
                case 2, bw = drawEllipse(128,128, 40+2*k, 40+2*k);
                case 3, bw = drawEllipse(100,140, 30+2*k, 26+2*k);
                case 4, bw = drawRandomBlob(256, 8+k, 0.6, 0.8);
                otherwise, bw = drawEllipse(128,128,30,30);
            end
            mask = imgaussfilt(double(bw),4)>0.2;
            I(mask) = uint8(30+20*c);
            imwrite(I, fullfile(clsFolder, sprintf('placeholder_%02d.jpg',k)));
        end
    end
    fprintf('Template dataset created at: %s\n', destFolder);
end

function bw = drawEllipse(cx,cy,a,b)
    [X,Y] = meshgrid(1:256,1:256);
    bw = ((X-cx).^2)/(a^2) + ((Y-cy).^2)/(b^2) <= 1;
end

function bw = drawRandomBlob(sz,numPoints,radiusFactor,irregularity)
    bw = false(sz,sz); rng('shuffle');
    for i=1:numPoints
        cx=randi([30,sz-30]); cy=randi([30,sz-30]);
        r=round(10+radiusFactor*5+irregularity*randn*5);
        [X,Y]=meshgrid(1:sz,1:sz);
        g=exp(-((X-cx).^2+(Y-cy).^2)/(2*(r^2)));
        bw=bw|(g>0.2);
    end
    se=strel('disk',randi([2,8]));
    bw=imopen(bw,se);
    bw=imclose(bw,se);
end

function mask = createMaskFromImage(img)
    imgSmall=imresize(img,[256 256]);
    gray=im2gray(imgSmall);
    gray=imadjust(gray);
    mask=imbinarize(gray,'adaptive','Sensitivity',0.45);
    mask=imcomplement(mask);
    mask=imfill(mask,'holes');
    mask=bwareaopen(mask,200);
    se=strel('disk',5);
    mask=imopen(mask,se);
    mask=imclose(mask,se);
    cc=bwconncomp(mask);
    if cc.NumObjects==0
        mask=false(size(mask)); return;
    end
    statsAll=regionprops(cc,'Area');
    [~,idxMax]=max([statsAll.Area]);
    mask=false(size(mask));
    mask(cc.PixelIdxList{idxMax})=true;
end

function feat = extractFeaturesFromImage(img)
    imgSmall=imresize(img,[256 256]);
    gray=im2gray(imgSmall);
    gray=imadjust(gray);
    bw=imbinarize(gray,'adaptive','Sensitivity',0.45);
    bw=imcomplement(bw);
    bw=imfill(bw,'holes');
    bw=bwareaopen(bw,200);
    se=strel('disk',5);
    bw=imopen(bw,se);
    bw=imclose(bw,se);
    cc=bwconncomp(bw);
    if cc.NumObjects==0, feat=zeros(1,8); return; end
    statsAll=regionprops(cc,'Area','Perimeter','Eccentricity','Solidity','Extent','MajorAxisLength','MinorAxisLength');
    [~,idxMax]=max([statsAll.Area]);
    p=statsAll(idxMax);
    area=p.Area; perim=max(p.Perimeter,eps);
    roundness=4*pi*area/(perim^2);
    feat=[p.Area,p.Perimeter,p.Eccentricity,p.Solidity,p.Extent,p.MajorAxisLength,p.MinorAxisLength,roundness];
end
