% Afreen Babar
% December 12, 2026
%% ESC 113 - Concrete compressive strength
clear; close all; clc
disp(version)
T = readtable('Concrete_Data.xls','VariableNamingRule','preserve');
names = {'Cement','Slag','FlyAsh','Water','Plasticizer','Coarse','Fine','Age','Strength'};
T.Properties.VariableNames = names;
disp(T(1:5,:))
disp(size(T))
disp(T.Properties.VariableNames)
disp(varfun(@class,T,'OutputFormat','cell'))
disp(sum(ismissing(T)))
assert(isequal(size(T),[1030 9]) && ~any(ismissing(T),'all'))
summary(T)
X = T{:,1:8};
y = T.Strength;

%% Explore the full dataset before modeling
if ~isfolder('figures'), mkdir('figures'); end
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); histogram(y,0:5:90,'FaceColor','k')
xlabel('Strength (MPa)'); ylabel('Observations'); title('Concrete strength distribution')
saveplot('histogram')
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); scatter(T.Age,y,10,'k')
xlabel('Curing age (days)'); ylabel('Strength (MPa)'); title('Strength by age')
saveplot('age')
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); scatter(T.Cement,y,10,'k')
xlabel('Cement (kg/m^3)'); ylabel('Strength (MPa)'); title('Strength by cement content')
saveplot('cement')
R = corrcoef(T{:,:});
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); h = heatmap(names,names,R,'Colormap',gray(128),'ColorLimits',[-1 1]);
h.Title = 'Pearson correlations'; h.XLabel = 'Variable'; h.YLabel = 'Variable';
saveplot('correlations')
disp(R(:,9)')
disp([mean(y) median(y) min(y) max(y)])
disp([mean(y(T.Age==7)) mean(y(T.Age==28)) mean(y(T.Age==90))])
disp(histcounts(y,0:5:90))

%% Reproducible holdout. Raw units preserve linear coefficient interpretation.
rng(113,'twister')
split = cvpartition(numel(y),'HoldOut',0.20);
trainRows = training(split); testRows = test(split);
xTrain = X(trainRows,:); yTrain = y(trainRows);
actual = y(testRows);
models = {fitlm(xTrain,yTrain), fitrtree(xTrain,yTrain), ...
    fitrensemble(xTrain,yTrain,'Method','Bag','NumLearningCycles',150, ...
    'Learners',templateTree('NumVariablesToSample',8,'MinLeafSize',5))};
labels = ["Linear";"Tree";"Bagged"];
prediction = zeros(numel(actual),3);
scores = zeros(3,3);
for k = 1:3
    prediction(:,k) = predict(models{k},X(testRows,:));
    scores(k,:) = evaluate(actual,prediction(:,k));
end
results = table(labels,scores(:,1),scores(:,2),scores(:,3), ...
    'VariableNames',{'Model','MAE','RMSE','R2'});
disp(results)
writetable(results,'metrics.csv')
[~,best] = min(scores(:,2));
estimate = prediction(:,best);
residual = actual - estimate;
disp([sum(trainRows) sum(testRows)])
disp([mean(residual(actual<20)) mean(residual(actual>=50))])
disp([sum(actual<20) sum(actual>=50) sum(abs(residual)>10)])
importance = predictorImportance(models{3});
disp(100*importance/sum(importance))
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); scatter(actual,estimate,15,'k'); hold on
plot([0 90],[0 90],'k--'); axis equal; xlim([0 90]); ylim([0 90])
xlabel('Measured strength (MPa)'); ylabel('Predicted strength (MPa)')
title(labels(best) + " predictions and perfect agreement")
saveplot('predictions')
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); scatter(actual,residual,15,'k'); yline(0,'k--')
xlabel('Measured strength (MPa)'); ylabel('Measured minus predicted (MPa)')
title(labels(best) + " prediction errors")
saveplot('residuals')
figure('Visible','off','Position',[100 100 780 520],'Theme','light'); bar(100*importance/sum(importance),'k')
xticks(1:8); xticklabels(names(1:8)); xtickangle(35)
xlabel('Predictor'); ylabel('Relative importance (%)'); title('Bagged tree split importance')
saveplot('importance')
writetable(table(actual,estimate,residual),'test_results.csv')
zip('verified_results.zip',{'figures','metrics.csv','test_results.csv'})
disp('Analysis finished')

function s = evaluate(y,p)
    err = y-p;
    s = [mean(abs(err)),sqrt(mean(err.^2)),1-sum(err.^2)/sum((y-mean(y)).^2)];
end

function saveplot(name)
    file = fullfile('figures',[name '.png']);
    print(gcf,file,'-dpng','-r130')
    info = imfinfo(file);
    assert(info.Width > 400)
    close(gcf)
end

