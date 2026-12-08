
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>


Adafruit_MPU6050 mpu;


BLECharacteristic *pCharacteristic;


#define SERVICE_UUID \
"12345678-1234-1234-1234-123456789001"


#define CHARACTERISTIC_UUID \
"12345678-1234-1234-1234-123456789002"


unsigned long previousTime = 0;


const unsigned long sampleInterval = 20; // 50 Hz


void setup() {
  Serial.begin(115200);


  Wire.begin(21, 22);


  // Initialize MPU6050
  if (!mpu.begin()) {
    Serial.println("MPU6050 not detected!");
    while (1) {
      delay(10);
    }
  }


  Serial.println("MPU6050 connected!");


  // Configure accelerometer range
  // Using 2g's because we are working within a small 10Hz range of measurements
  mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);


  // Initialize Bluetooth
  BLEDevice::init("ESP32_MPU6050");


  BLEServer *pServer = BLEDevice::createServer();


  BLEService *pService =
    pServer->createService(SERVICE_UUID);


  pCharacteristic =
    pService->createCharacteristic(
      CHARACTERISTIC_UUID,
      BLECharacteristic::PROPERTY_READ |
      BLECharacteristic::PROPERTY_NOTIFY
    );


  pCharacteristic->addDescriptor(new BLE2902());


  pService->start();


  BLEAdvertising *pAdvertising =
    BLEDevice::getAdvertising();


  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->start();


  Serial.println("Bluetooth advertising started!");
  Serial.println("Device name: ESP32_MPU6050");
}


void loop() {


  unsigned long currentTime = millis();


  if (currentTime - previousTime >= sampleInterval) {


    previousTime = currentTime;


    sensors_event_t accel, gyro, temp;


    mpu.getEvent(&accel, &gyro, &temp);


    char data[80];
    
    snprintf(data, sizeof(data),
      "%.3f,%.3f,%.3f", 
      accel.acceleration.x,
      accel.acceleration.y,
      accel.acceleration.z
    );


    // Send measurements over BLE
    pCharacteristic->setValue(data);
    pCharacteristic->notify();


    // Also display measurements over USB Serial
    Serial.println(data);
  }
}