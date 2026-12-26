#include <vector>
#include <iostream>
#include <cmath>
using namespace std;

// method signatures so main knows what to reference when calling methods
float loss(float actual, float predicted);
float predict(float w1, float w2, float x1, float x2, float bias);
float averageLoss(const vector<vector <int>>& examples, float w1, float w2, float bias);
float updateWeight1(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate);
float updateWeight2(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate);
void updateParameters(float& w1, float& w2, float& bias, const vector<vector<int>>& examples, float learningRate);


int main() {
  float w1 = 0.2;
  float w2 = 0.8;
  float bias = 0;
  float learningRate = 0.01;
  // x1, x2, expected result
  const vector<vector <int>>& examples = {{2, 3, 5}, {4, 7, 11}, {1, 9, 10}, {8, 2, 10}};
  const vector<vector <int>>& xorExamples = {{0,0,0}, {0,1,1}, {1,0,1}, {1,1,0}};
  
  cout << "Original weights: " << endl;
  cout << w1 << endl << w2 << endl;

  cout << "Original Average Loss: " << endl;
  cout << averageLoss(xorExamples, w1, w2, bias) << endl;

  for (int i = 0; i < 5000; i++) {
    updateParameters(w1, w2, bias, xorExamples, learningRate);
    cout << "Average Loss " << i + 1 << ":" << endl;
    cout << averageLoss(xorExamples, w1, w2, bias) << endl;

    cout << "Weight 1: " << w1 << endl;
    cout << "Weight 2: " << w2 << endl;
    cout << "Bias: " << bias << endl;
  }
}

float loss(float actual, float predicted) {
  return pow((actual - predicted), 2);
}

float predict(float w1, float w2, float x1, float x2, float bias) {
  return (x1 * w1) + (x2 * w2) + bias;
}

float averageLoss(const vector<vector <int>>& examples, float w1, float w2, float bias) {
  float lossSum = 0;

  for (int i = 0; i < examples.size(); i++) {
    int x1 = examples[i][0];
    int x2 = examples[i][1];

    float pred = predict(w1, w2, x1, x2, bias);

    lossSum += loss(examples[i][2], pred);
  }

  return lossSum / examples.size();
}


// gradient descent where we minimize our loss function by averaging gradients across examples to get an averaged
// "direction" of where to move the weight where it leads to loss decreasing

float updateWeight1(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate) {
  float gradSum = 0.0;

  for (vector<int> info : examples) {
    float prediction = predict(w1, w2, info[0], info[1], bias);
    cout << "Prediction: " << prediction << endl;

    float gradient = (2 * (prediction - info[2])) * info[0];

    cout << "Gradient: " << gradient << endl;

    gradSum += gradient;
  }

  float gradAverage = gradSum / examples.size();
  cout << "Average gradient: " << gradAverage << endl; 

  float newWeight = w1 - (learningRate * gradAverage);

  cout << "New weight: " << newWeight << endl;

  return newWeight;
}

float updateWeight2(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate) {
  float gradSum = 0.0;

  for (vector<int> info : examples) {
    float prediction = predict(w1, w2, info[0], info[1], bias);
    cout << "Prediction: " << prediction << endl;

    float gradient = (2 * (prediction - info[2])) * info[1];

    cout << "Gradient: " << gradient << endl;

    gradSum += gradient;
  }

  float gradAverage = gradSum / examples.size();
  cout << "Average gradient: " << gradAverage << endl; 

  float newWeight = w2 - (learningRate * gradAverage);

  cout << "New weight: " << newWeight << endl;

  return newWeight;
}



void updateParameters(float& w1, float& w2, float& bias, const vector<vector<int>>& examples, float learningRate) {
  vector<float> gradSums(3);
  for (vector<int> info : examples) {
    float prediction = predict(w1, w2, info[0], info[1], bias);

    float gradInitial = 2 * (prediction - info[2]); 

    gradSums[0] += gradInitial * info[0];
    gradSums[1] += gradInitial * info[1];
    gradSums[2] += gradInitial;
  }

  float w1Grad = gradSums[0] / examples.size();
  float w2Grad = gradSums[1] / examples.size();
  float biasGrad = gradSums[2] / examples.size();

  w1 -= learningRate * w1Grad;
  w2 -= learningRate * w2Grad;
  bias -= learningRate * biasGrad;
}

// manually moving weights up and down to see their independent loss and pick the one with the lowest loss

/*
float updateWeight1(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate) {
  float incWeight = w1 + learningRate;
  float decWeight = w1 - learningRate;

  float originalLoss = averageLoss(examples, w1, w2, bias);

  float incLoss = averageLoss(examples, incWeight, w2, bias);
  float decLoss = averageLoss(examples, decWeight, w2, bias);

  if (incLoss <= decLoss && incLoss < originalLoss) {
    return incWeight;
  } else if (decLoss <= incLoss && decLoss < originalLoss) {
    return decWeight;
  } else {
    return w1;
  }
}

float updateWeight2(const vector<vector <int>>& examples, float w1, float w2, float bias, float learningRate) {
  float incWeight = w2 + learningRate;
  float decWeight = w2 - learningRate;

  float originalLoss = averageLoss(examples, w1, w2, bias);

  float incLoss = averageLoss(examples, w1, incWeight, bias);
  float decLoss = averageLoss(examples, w1, decWeight, bias);

  if (incLoss <= decLoss && incLoss < originalLoss) {
    return incWeight;
  } else if (decLoss <= incLoss && decLoss < originalLoss) {
    return decWeight;
  } else {
    return w2;
  }
*/
