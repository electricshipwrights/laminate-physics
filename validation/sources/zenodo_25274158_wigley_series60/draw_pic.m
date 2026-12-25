
clc; clear; close all;

size_word = 48;

%% ====================== User Settings ======================
use_custom_range = false;
% use_custom_range = true; 
x_move = 0;

ytick_num = 3;

x_range = [1 7];
y_range = [0.5 2.5];
width = 4;

%% ====================== Curve Style Selection ======================
% 1 = Solid lines, 2 = Lines with markers
curve_style_option = menu('Select curve style for present method','Solid lines','Lines with markers');

%% ====================== File Selection ======================
[filename, pathname] = uigetfile('*.txt', 'Select data file');
if isequal(filename,0)
    disp('File selection cancelled by user');
    return;
end
filepath = fullfile(pathname, filename);

%% ====================== Read Data File ======================

fid = fopen(filepath,'r','n','UTF-8');

if fid == -1
    error('Unable to open file: %s', filepath);
end

% Skip the initial comment lines beginning with #
while true
    current_line = fgetl(fid);

    if ~ischar(current_line)
        fclose(fid);
        error('No valid header found in the file');
    end

    if ~startsWith(strtrim(current_line),'#')
        break;
    end
end

% Write the remaining content to a temporary file
temp_filepath = [tempname '.txt'];
fid_temp = fopen(temp_filepath,'w','n','UTF-8');

fprintf(fid_temp,'%s\n',current_line);

while ~feof(fid)
    current_line = fgetl(fid);
    if ischar(current_line)
        fprintf(fid_temp,'%s\n',current_line);
    end
end

fclose(fid);
fclose(fid_temp);

% Read the header and data from the temporary file
fid = fopen(temp_filepath,'r','n','UTF-8');

first_line  = fgetl(fid);
var_names   = strsplit(first_line,';');

second_line = fgetl(fid);
unit_names  = strsplit(second_line,';');

legend_line = fgetl(fid);
fclose(fid);

data_all = readmatrix(temp_filepath,'NumHeaderLines',3);

% Delete the temporary file
delete(temp_filepath);

nCols   = size(data_all,2);
nGroups = nCols/2;

x = cell(1,nGroups);
y = cell(1,nGroups);

for i = 1:nGroups
    xi = data_all(:,2*i-1);
    yi = data_all(:,2*i);
    while ~isempty(xi) && xi(end)==0 && yi(end)==0
        xi(end) = [];
        yi(end) = [];
    end
    x{i} = xi - x_move;
    y{i} = yi;
end

%% ====================== Legend Names (Add Spaces) ======================
legend_names_raw = strsplit(legend_line,';');
legend_names = cell(size(legend_names_raw));

for i = 1:length(legend_names_raw)
    legend_names{i} = [ strtrim(legend_names_raw{i}) ];;
end

%% ====================== Plotting ======================
figure;

% ===== Fixed color order (no yellow, publication quality) =====
color_order = [
    0.0000 0.4470 0.7410  % Blue
    0.55 0.27 0.07  % Brown
    1.0000 0.0000 0.0000  % Red
    0.4940 0.1840 0.5560  % Purple
    0.4660 0.6740 0.1880  % Green
    0.6350 0.0780 0.1840  % Dark red
];
set(gca,'ColorOrder',color_order,'NextPlot','replacechildren');
hold on;

lineStyles = {'-','--',':','-.'};
markerStyles = {'o','+','x','s','^','d','v','>','<','p','h'};
marker_idx = 0;
lineSt_idx=0;
i_square=1;
for i = 1:nGroups
    lname = legend_names_raw{i};
    
    % Get the color corresponding to the current curve index
    current_color = color_order(mod(i-1, size(color_order,1)) + 1, :);

    % if contains(lower(lname),'experiment') || contains(lname,'EXP') || contains(lname,'Tang')|| contains(lname,'Shi')
    if contains(lower(lname),'LLM') || contains(lname,'Peng')|| contains(lname,'EXP') || contains(lname,'Tang')|| contains(lname,'Shi')|| contains(lname,'Huan')|| contains(lname,'Magee')
        % Solid lines
        lineSt_idx = lineSt_idx+1;
        lineSt = lineStyles{mod(lineSt_idx-1, length(lineStyles)) + 1};
        plot(x{i}, y{i}, ...
            lineSt, ...
            'Color', current_color, ...
            'LineWidth', width);
    elseif contains(upper(lname),'UT')|| contains(lname,'SRI')|| contains(lname,'IHI')|| contains(lname,'experiment')

        % Experimental data: cycle through circles, squares, and crosses
        markers = {'s', '^' ,'o', '+'};
        marker = markers{mod(i_square-1,length(markers))+1};

        plot(x{i}, y{i}, ...
            'LineStyle', 'none', ...
            'Marker', marker, ...
            'Color', current_color, ...
            'MarkerSize', 24, ...
            'LineWidth', width);
        i_square=i_square+1;
    else 
        % ===== Numerical curves =====
        if curve_style_option == 1
            % Solid lines
            plot(x{i}, y{i}, ...
                lineStyles{mod(i-1,length(lineStyles))+1}, ...
                'Color', current_color, ...
                'LineWidth', width);
        else
             % ===== Lines with markers (direct connection + markers) =====
            % ===== Lines with markers (direct connection + markers) =====
            marker_idx = marker_idx + 1;
            lineSt_idx = lineSt_idx+1;
            marker = markerStyles{mod(marker_idx-1, length(markerStyles)) + 1};
            lineSt = lineStyles{mod(lineSt_idx-1, length(lineStyles)) + 1};

            % Plot directly using the original data points
            plot(x{i}, y{i}, ...
                [lineSt marker], ...
                'Color', current_color, ...
                'LineWidth', width, ...
                'MarkerSize', 24, ...
                'MarkerFaceColor','none');
            % ===== Lines with markers (spline interpolation + markers) =====
        % marker_idx = marker_idx + 1;
        % 
        % marker = markerStyles{mod(marker_idx-1, length(markerStyles)) + 1};
        % lineSt = lineStyles{mod(i-1, length(lineStyles)) + 1};
        % 
        % % Generate a smooth curve using spline interpolation
        % x_data = x{i};
        % y_data = y{i};
        % 
        % % Generate denser interpolation points
        % x_smooth = linspace(min(x_data), max(x_data), 100);
        % y_smooth = spline(x_data, y_data, x_smooth);
        % 
        % % Find the indices of the original data points in the smoothed array
        % marker_indices = zeros(1, length(x_data));
        % for j = 1:length(x_data)
        %     [~, marker_indices(j)] = min(abs(x_smooth - x_data(j)));
        % end
        % 
        % % Plot the smooth curve and display markers at the original data points
        % plot(x_smooth, y_smooth, ...
        %     [lineSt marker], ...
        %     'Color', current_color, ...
        %     'LineWidth', width, ...
        %     'MarkerSize', 24, ...
        %     'MarkerFaceColor','none', ...
        %     'MarkerIndices', marker_indices);  % Display markers at the original data points
        end
    end
end

%% ====================== Axis Labels ======================
x_label_str = ['$' strtrim(var_names{1}) '$'];
if ~isempty(strtrim(unit_names{1}))
    x_label_str = ['$' strtrim(var_names{1}) ' \, (\mathrm{' strtrim(unit_names{1}) '})$'];
end

y_label_str = ['$' strtrim(var_names{2}) '$'];
if ~isempty(strtrim(unit_names{2}))
    y_label_str = ['$' strtrim(var_names{2}) ' \, (\mathrm{' strtrim(unit_names{2}) '})$'];
end

xlabel(x_label_str,'Interpreter','latex',...
       'FontName','Times New Roman','FontSize',size_word);
ylabel(y_label_str,'Interpreter','latex',...
       'FontName','Times New Roman','FontSize',size_word);

set(gca,'FontName','Times New Roman','FontSize',size_word);
% 
%% ====================== Legend ======================
hLegend = legend(legend_names,'Interpreter','latex');

set(hLegend,'FontName','Times New Roman', ...
            'FontSize',size_word, ...
            'Position',[0.6 0.57 0.15 0.1]);

% Semi-transparent background
hLegend.BoxFace.ColorType = 'truecoloralpha';
hLegend.BoxFace.ColorData = uint8([255;255;255;200]);

% Legend line length
hLegend.ItemTokenSize = [140 18];

%% ====================== Axis Limits ======================
if use_custom_range
    xlim(x_range);
    ylim(y_range);
    % yticks(linspace(y_range(1), y_range(2), ytick_num));
end

pbaspect([2 1 1]);
box on;
